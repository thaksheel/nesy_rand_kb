import json
import os
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Iterator, List, Set, Tuple

import pandas as pd
from tqdm import tqdm

from .config import Config, EvalConfig
from .data import load_baseline, load_randkb
from .llm_provider import LLMProvider
from .methods import NESY_METHODS, NesySolver, PromptingSolver, Solver
from .metrics import GROUP, summarize
from .prompts import PromptBuilder
from .utils import RANDKB, Example

RECORD_COLUMNS = [
    "model",
    "method",
    "family",
    "dataset",
    "kb_id",
    "qid",
    "uid",
    "sample",
    "query",
    "label",
    "pred",
    "depth",
    "steps",
    "input_tokens",
    "output_tokens",
    "llm_calls",
    "options",
    "reasoning",
]


class Evaluator:
    """Run one method over a list of examples, `n_samples` times each.

    Every (example, sample) result is appended to
    ``<out_dir>/records/<model>__<method>__<dataset>.jsonl`` with the raw response, so
    a run can be resumed and every answer can be inspected later.

    Parameters
    ----------
    cfg : EvalConfig
        Uses `n_samples`, `out_dir` and `resume`.
    """

    def __init__(self, cfg: EvalConfig):
        self.cfg = cfg
        self.lock = threading.Lock()

    def path(self, model: str, method: str, dataset: str) -> str:
        name = f"{model}__{method}__{dataset}.jsonl".replace("/", "-")
        return os.path.join(self.cfg.out_dir, "records", name)

    @staticmethod
    def read(path: str) -> List[dict]:
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def _record(self, model: str, solver: Solver, ex: Example, sample: int) -> dict:
        p = solver.solve(ex, sample)
        return dict(
            model=model,
            method=solver.name,
            family=ex.family,
            dataset=ex.dataset,
            kb_id=ex.kb_id,
            qid=ex.qid,
            uid=ex.uid,
            sample=sample,
            query=ex.query,
            label=ex.label,
            pred=p.answer,
            depth=ex.depth,
            steps=p.steps,
            input_tokens=p.input_tokens,
            output_tokens=p.output_tokens,
            llm_calls=p.llm_calls,
            options="|".join(ex.options),
            reasoning=p.reasoning,
            response=p.response,
        )

    def evaluate(
        self, model: str, solver: Solver, examples: List[Example], workers: int = 1
    ) -> pd.DataFrame:
        """Answer every example `n_samples` times and return the records.

        Parameters
        ----------
        model : str
            Model label stored in the records.
        solver : Solver
        examples : list of Example
            Examples of one dataset.
        workers : int, default=1
            Parallel calls; use 1 for local models.

        Returns
        -------
        DataFrame
            One row per example and sample, including rows from earlier runs
            when `resume` is True. Calls that raise are warned about, not
            saved, and retried on the next run.
        """
        if not examples:
            return pd.DataFrame(columns=RECORD_COLUMNS + ["response"])
        path = self.path(model, solver.name, examples[0].dataset)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        uids = {e.uid for e in examples}
        old = (
            [r for r in self.read(path) if r["uid"] in uids] if self.cfg.resume else []
        )
        done: Set[Tuple[str, int]] = {(r["uid"], r["sample"]) for r in old}
        todo = [
            (e, s)
            for e in examples
            for s in range(self.cfg.n_samples)
            if (e.uid, s) not in done
        ]
        new: List[dict] = []
        desc = f"{model} | {solver.name} | {examples[0].dataset}"
        with open(path, "a" if self.cfg.resume else "w") as f, ThreadPoolExecutor(
            max(workers, 1)
        ) as pool:
            futures = {
                pool.submit(self._record, model, solver, e, s): (e, s) for e, s in todo
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
                try:
                    r = fut.result()
                except Exception as err:
                    e, s = futures[fut]
                    warnings.warn(f"{desc}: {e.uid} sample {s} failed: {err!r}")
                    continue
                with self.lock:
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                new.append(r)
        rows = [r for r in old + new if r["sample"] < self.cfg.n_samples]
        return pd.DataFrame(rows, columns=RECORD_COLUMNS + ["response"])


class Benchmark:
    """Evaluate every model with every prompting strategy and NeSy method.

    Parameters
    ----------
    config : Config
        Master configuration from the run file.

    Examples
    --------
    >>> records = Benchmark(cfg).run()
    >>> summary = summarize(records)
    """

    def __init__(self, config: Config):
        self.config = config
        self.evaluator = Evaluator(config.evaluation)

    def load_examples(self) -> Dict[Tuple[str, str], List[Example]]:
        """Examples grouped by ``(family, dataset)``."""
        self.config = self.config
        out: Dict[Tuple[str, str], List[Example]] = {}
        if self.config.evaluation.run:
            out[("randkb", RANDKB)] = load_randkb(
                self.config.preprocess.out_dir,
                self.config.evaluation.kb_ids,
                self.config.evaluation.limit_per_kb,
            )
        if self.config.baselines.run:
            for d in self.config.baselines.datasets:
                out[("baseline", d)] = load_baseline(
                    self.config.baselines.data_dir,
                    d,
                    self.config.baselines.split,
                    self.config.baselines.limit,
                )
        return out

    def solvers(self, llm: LLMProvider, pool: List[Example]) -> Iterator[Solver]:
        """Prompting strategies first, then the NeSy methods in ``Config.nesy``.

        NeSy methods that do not implement ``solve`` yet are skipped with a warning.
        """
        ref = ""
        if self.config.evaluation.reference_path:
            with open(self.config.evaluation.reference_path) as f:
                ref = f.read()
        for p in self.config.prompts:
            yield PromptingSolver(
                llm, PromptBuilder(p, pool, ref, self.config.baselines.num_examples)
            )
        for name in self.config.nesy:
            cls = NESY_METHODS[name]
            if cls.solve is NesySolver.solve:
                warnings.warn(
                    f"NeSy method {name!r} is not implemented yet; skipping it."
                )
                continue
            yield cls(llm)

    def run(self) -> pd.DataFrame:
        """Run the whole evaluation and save the records and summaries.

        Writes ``records.csv``, ``summary.csv`` and ``summary_by_depth.csv``
        to ``EvalConfig.out_dir``.

        Returns
        -------
        DataFrame
            All records, one row per problem, sample, model and method.
        """
        data = self.load_examples()
        pool = [e for exs in data.values() for e in exs]
        frames = []
        for mc in self.config.models:
            llm = LLMProvider(mc)
            workers = mc.max_workers if llm.parallel else 1
            for solver in self.solvers(llm, pool):
                for (family, _), examples in data.items():
                    if family in solver.families and examples:
                        frames.append(
                            self.evaluator.evaluate(mc.name, solver, examples, workers)
                        )
            llm.close()
        records = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(columns=RECORD_COLUMNS)
        )
        self.save(records)
        return records

    def save(self, records: pd.DataFrame):
        out = self.config.evaluation.out_dir
        os.makedirs(out, exist_ok=True)
        records.drop(columns=["response"], errors="ignore").to_csv(
            os.path.join(out, "records.csv"), index=False
        )
        if len(records):
            summarize(records).to_csv(os.path.join(out, "summary.csv"), index=False)
            summarize(records, GROUP + ("depth",)).to_csv(
                os.path.join(out, "summary_by_depth.csv"), index=False
            )
