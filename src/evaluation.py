import glob
import json
import os
from typing import List, Optional

import pandas as pd
from tqdm import tqdm

from .config import EvalConfig, ModelConfig
from .data import Example
from .llm import LLM
from .prompts import Prompt, PromptBuilder, parse_response

COLUMNS = [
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
    "reasoning_tokens",
    "seconds",
    "cost_usd",
    "options",
    "reasoning",
    "response",
]


class Evaluator:
    """Ask every model every example with every prompt, `n_samples` times, one call at a time.

    Every answer is appended to ``<out_dir>/records/<model>__<method>__<dataset>.jsonl``
    as soon as it arrives, so a stopped run can be resumed and answers can be
    inspected while the run is going.

    Parameters
    ----------
    cfg : EvalConfig
    """

    def __init__(self, cfg: EvalConfig):
        self.cfg = cfg

    def run(
        self, models: List[ModelConfig], prompts: List[Prompt], examples: List[Example]
    ) -> pd.DataFrame:
        """Run the evaluation and return the records.

        Loops are, from outer to inner: model, prompt, dataset, example, sample.
        Each model is loaded once and freed before the next one.

        Parameters
        ----------
        models : list of ModelConfig
        prompts : list of Prompt
        examples : list of Example
            Problems of every dataset to evaluate. Few-shot examples are drawn
            from this list too.

        Returns
        -------
        DataFrame
            One row per model, prompt, example and sample, with the columns in
            ``COLUMNS``; rows from earlier runs are included when `resume` is True.
        """
        c = self.cfg
        reference = ""
        if c.reference_path:
            with open(c.reference_path) as f:
                reference = f.read()
        datasets = list(dict.fromkeys(e.dataset for e in examples))
        os.makedirs(os.path.join(c.out_dir, "records"), exist_ok=True)
        rows = []
        for mc in models:
            llm = None
            for prompt in prompts:
                builder = PromptBuilder(
                    prompt, examples, reference, c.baseline_num_examples
                )
                for dataset in datasets:
                    subset = [e for e in examples if e.dataset == dataset]
                    path = os.path.join(
                        c.out_dir,
                        "records",
                        f"{mc.name}__{prompt.name}__{dataset}.jsonl".replace("/", "-"),
                    )
                    uids = {e.uid for e in subset}
                    saved = []
                    if c.resume and os.path.exists(path):
                        with open(path) as f:
                            saved = [json.loads(line) for line in f if line.strip()]
                        saved = [
                            r
                            for r in saved
                            if r["uid"] in uids and r["sample"] < c.n_samples
                        ]
                    done = {(r["uid"], r["sample"]) for r in saved}
                    rows.extend(saved)
                    todo = [
                        (e, s)
                        for e in subset
                        for s in range(c.n_samples)
                        if (e.uid, s) not in done
                    ]
                    if not todo:
                        print(
                            f"{mc.name} | {prompt.name} | {dataset}: all {len(done)} answers already saved"
                        )
                        continue
                    if llm is None:
                        print(f"Loading {mc.name} ({mc.model_id})")
                        llm = LLM(mc)
                    with open(path, "a" if c.resume else "w") as f:
                        bar = tqdm(todo, desc=f"{mc.name} | {prompt.name} | {dataset}")
                        for ex, sample in bar:
                            out = llm.invoke(
                                builder.messages(ex), thinking=prompt.use_thinking
                            )
                            answer, reasoning, steps = parse_response(
                                out["response"], ex.options
                            )
                            cost = None
                            if mc.price_in is not None and mc.price_out is not None:
                                cost = (
                                    out["input_tokens"] * mc.price_in
                                    + out["output_tokens"] * mc.price_out
                                ) / 1e6
                            record = dict(
                                model=mc.name,
                                method=prompt.name,
                                family=ex.family,
                                dataset=ex.dataset,
                                kb_id=ex.kb_id,
                                qid=ex.qid,
                                uid=ex.uid,
                                sample=sample,
                                query=ex.query,
                                label=ex.label,
                                pred=answer,
                                depth=ex.depth,
                                steps=steps,
                                input_tokens=out["input_tokens"],
                                output_tokens=out["output_tokens"],
                                reasoning_tokens=out["reasoning_tokens"],
                                seconds=round(out["seconds"], 3),
                                cost_usd=cost,
                                options="|".join(ex.options),
                                reasoning=reasoning,
                                response=out["response"],
                            )
                            f.write(json.dumps(record) + "\n")
                            f.flush()
                            rows.append(record)
                            bar.set_postfix(
                                pred=answer, gold=ex.label, out_tok=out["output_tokens"]
                            )
            if llm is not None:
                llm.close()
        return pd.DataFrame(rows, columns=COLUMNS)

    @staticmethod
    def load_records(out_dir: str, n_samples: Optional[int] = None) -> pd.DataFrame:
        """Load every saved answer under ``<out_dir>/records``, including unfinished runs.

        Parameters
        ----------
        out_dir : str
            ``EvalConfig.out_dir`` of the run.
        n_samples : int or None, default=None
            Keep samples ``0 .. n_samples - 1``. None keeps all.

        Returns
        -------
        DataFrame
            Same columns as ``run`` returns.
        """
        rows = []
        for path in sorted(glob.glob(os.path.join(out_dir, "records", "*.jsonl"))):
            with open(path) as f:
                rows.extend(json.loads(line) for line in f if line.strip())
        df = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates(
            ["model", "method", "uid", "sample"], keep="last"
        )
        if n_samples is not None:
            df = df[df["sample"] < n_samples]
        return df.reset_index(drop=True)
