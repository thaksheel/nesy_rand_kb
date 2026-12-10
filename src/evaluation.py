import glob
import json
import os
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Iterator, List, Optional, Set, Tuple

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
    "model", "method", "family", "dataset", "kb_id", "qid", "uid", "sample", "query", "label", "pred",
    "depth", "steps", "input_tokens", "output_tokens", "llm_calls", "options", "reasoning",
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
            model=model, method=solver.name, family=ex.family, dataset=ex.dataset, kb_id=ex.kb_id,
            qid=ex.qid, uid=ex.uid, sample=sample, query=ex.query, label=ex.label, pred=p.answer,
            depth=ex.depth, steps=p.steps, input_tokens=p.input_tokens, output_tokens=p.output_tokens,
            llm_calls=p.llm_calls, options="|".join(ex.options), reasoning=p.reasoning, response=p.response,
        )

    def evaluate(self, model: str, solver: Solver, examples: List[Example], workers: int = 1) -> pd.DataFrame:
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
        old = [r for r in self.read(path) if r["uid"] in uids] if self.cfg.resume else []
        done: Set[Tuple[str, int]] = {(r["uid"], r["sample"]) for r in old}
        todo = [(e, s) for e in examples for s in range(self.cfg.n_samples) if (e.uid, s) not in done]
        new: List[dict] = []
        desc = f"{model} | {solver.name} | {examples[0].dataset}"
        with open(path, "a" if self.cfg.resume else "w") as f, ThreadPoolExecutor(max(workers, 1)) as pool:
            futures = {pool.submit(self._record, model, solver, e, s): (e, s) for e, s in todo}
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
    cfg : Config
        Master configuration from the run file.

    Examples
    --------
    >>> records = Benchmark(cfg).run()
    >>> summary = summarize(records)
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.evaluator = Evaluator(cfg.evaluation)

    def load_examples(self) -> Dict[Tuple[str, str], List[Example]]:
        """Examples grouped by ``(family, dataset)``."""
        c = self.cfg
        out: Dict[Tuple[str, str], List[Example]] = {}
        if c.evaluation.run:
            out[("randkb", RANDKB)] = load_randkb(c.preprocess.out_dir, c.evaluation.kb_ids, c.evaluation.limit_per_kb)
        if c.baselines.run:
            for d in c.baselines.datasets:
                out[("baseline", d)] = load_baseline(c.baselines.data_dir, d, c.baselines.split, c.baselines.limit)
        return out

    def solvers(self, llm: LLMProvider, pool: List[Example]) -> Iterator[Solver]:
        """Prompting strategies first, then the NeSy methods in ``Config.nesy``.

        NeSy methods that do not implement ``solve`` yet are skipped with a warning.
        """
        ref = ""
        if self.cfg.evaluation.reference_path:
            with open(self.cfg.evaluation.reference_path) as f:
                ref = f.read()
        for p in self.cfg.prompts:
            yield PromptingSolver(llm, PromptBuilder(p, pool, ref, self.cfg.baselines.num_examples))
        for name in self.cfg.nesy:
            cls = NESY_METHODS[name]
            if cls.solve is NesySolver.solve:
                warnings.warn(f"NeSy method {name!r} is not implemented yet; skipping it.")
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
        for mc in self.cfg.models:
            llm = LLMProvider(mc)
            workers = mc.max_workers if llm.parallel else 1
            for solver in self.solvers(llm, pool):
                for (family, _), examples in data.items():
                    if family in solver.families and examples:
                        frames.append(self.evaluator.evaluate(mc.name, solver, examples, workers))
            llm.close()
        records = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=RECORD_COLUMNS)
        self.save(records)
        return records

    def save(self, records: pd.DataFrame):
        out = self.cfg.evaluation.out_dir
        os.makedirs(out, exist_ok=True)
        records.drop(columns=["response"], errors="ignore").to_csv(os.path.join(out, "records.csv"), index=False)
        if len(records):
            summarize(records).to_csv(os.path.join(out, "summary.csv"), index=False)
            summarize(records, GROUP + ("depth",)).to_csv(os.path.join(out, "summary_by_depth.csv"), index=False)


def load_records(out_dir: str = "./exports", n_samples: Optional[int] = None, complete_only: bool = False) -> pd.DataFrame:
    """Load every saved answer from ``<out_dir>/records/*.jsonl``, including unfinished runs.

    Parameters
    ----------
    out_dir : str, default="./exports"
        ``EvalConfig.out_dir`` of the run.
    n_samples : int or None, default=None
        Keep samples ``0 .. n_samples - 1``. None keeps every sample found.
    complete_only : bool, default=False
        Keep only queries answered in every sample of their model and method,
        so each sample's metrics cover the same queries. Needs `n_samples`.

    Returns
    -------
    DataFrame
        One row per query and sample, as returned by ``Benchmark.run``.
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "records", "*.jsonl"))):
        rows.extend(Evaluator.read(path))
    df = pd.DataFrame(rows, columns=RECORD_COLUMNS + ["response"])
    df = df.drop_duplicates(["model", "method", "uid", "sample"], keep="last")
    if n_samples is not None:
        df = df[df["sample"] < n_samples]
        if complete_only:
            n = df.groupby(["model", "method", "uid"])["sample"].transform("nunique")
            df = df[n == n_samples]
    return df.reset_index(drop=True)


def progress(records: pd.DataFrame) -> pd.DataFrame:
    """Queries answered and samples per query, by model, method and dataset."""
    g = records.groupby(["model", "method", "dataset"])
    return pd.DataFrame({
        "queries": g["uid"].nunique(),
        "answers": g.size(),
        "min_samples_per_query": g.apply(lambda x: x.groupby("uid").size().min()),
        "max_samples_per_query": g.apply(lambda x: x.groupby("uid").size().max()),
        "invalid": g["pred"].apply(lambda s: s.isna().sum()),
    }).reset_index()


def export_excel(records: pd.DataFrame, path: str = "./exports/results.xlsx") -> str:
    """Write the records and their metrics to one Excel workbook.

    Sheets: ``summary`` (metrics by model, method and dataset, mean and std
    over samples), ``by_depth`` (the same by reasoning step), ``progress``
    (how much of each run is done) and ``records`` (one row per query and
    sample, without the raw response).

    Parameters
    ----------
    records : DataFrame
        Output of ``load_records`` or ``Benchmark.run``.
    path : str, default="./exports/results.xlsx"

    Returns
    -------
    str
        The path written.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with pd.ExcelWriter(path) as xl:
        summarize(records).to_excel(xl, sheet_name="summary", index=False)
        summarize(records, GROUP + ("depth",)).to_excel(xl, sheet_name="by_depth", index=False)
        progress(records).to_excel(xl, sheet_name="progress", index=False)
        records.drop(columns=["response"], errors="ignore").to_excel(xl, sheet_name="records", index=False)
    return path
