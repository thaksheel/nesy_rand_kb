from typing import Dict, Sequence

import numpy as np
import pandas as pd

from .utils import BINARY

GROUP = ("model", "method", "family", "dataset")


def _f1(gold: np.ndarray, pred: np.ndarray, label: str) -> float:
    tp = np.sum((gold == label) & (pred == label))
    fp = np.sum((gold != label) & (pred == label))
    fn = np.sum((gold == label) & (pred != label))
    if tp + fp + fn == 0:
        return np.nan
    return 2 * tp / (2 * tp + fp + fn)


def run_metrics(df: pd.DataFrame, options: Sequence[str]) -> Dict[str, float]:
    """Metrics of one sample run over a set of problems.

    Parameters
    ----------
    df : DataFrame
        One row per problem with ``label``, ``pred`` (None when unparsed),
        ``depth``, ``steps``, ``input_tokens``, ``output_tokens`` and ``llm_calls``.
    options : sequence of str
        Possible answers of these problems.

    Returns
    -------
    dict
        ``accuracy``, ``balanced_accuracy``, ``f1_macro``, ``f1_<option>``,
        ``tp``, ``tn``, ``fp``, ``fn``, ``rmse``, ``mae``, ``invalid``,
        ``input_tokens``, ``output_tokens`` and ``llm_calls``.

    Notes
    -----
    Unparsed answers count as wrong. For True/False problems ``True`` is the
    positive class, so an unparsed answer is a false negative on a provable
    query and a false positive on an unprovable one; ``tp``, ``tn``, ``fp``
    and ``fn`` are NaN for problems with more than two options.
    ``f1_<option>`` is NaN when the option appears in neither the gold
    answers nor the predictions, and ``f1_macro`` averages the options
    present in the gold answers.
    ``rmse`` and ``mae`` compare the predicted reasoning steps with the gold
    proof depth, over problems with a known depth (``depth > 0``) and a
    predicted step count.
    """
    gold = df["label"].to_numpy(dtype=object)
    pred = df["pred"].fillna("__invalid__").to_numpy(dtype=object)
    correct = gold == pred
    present = [o for o in options if (gold == o).any()]
    out = {
        "accuracy": correct.mean(),
        "balanced_accuracy": np.mean([correct[gold == o].mean() for o in present]),
        "f1_macro": np.nanmean([_f1(gold, pred, o) for o in present]),
    }
    for o in options:
        out[f"f1_{o.lower().replace('-', '_')}"] = _f1(gold, pred, o)
    if tuple(options) == BINARY:
        pos, neg = gold == "True", gold == "False"
        out.update(
            tp=float(np.sum(pos & correct)),
            fn=float(np.sum(pos & ~correct)),
            tn=float(np.sum(neg & correct)),
            fp=float(np.sum(neg & ~correct)),
        )
    else:
        out.update(tp=np.nan, fn=np.nan, tn=np.nan, fp=np.nan)
    m = (df["depth"] > 0) & df["steps"].notna()
    err = (
        df.loc[m, "steps"].astype(float) - df.loc[m, "depth"].astype(float)
    ).to_numpy()
    out["rmse"] = float(np.sqrt(np.mean(err**2))) if len(err) else np.nan
    out["mae"] = float(np.mean(np.abs(err))) if len(err) else np.nan
    out["invalid"] = float((df["pred"].isna()).sum())
    out["input_tokens"] = df["input_tokens"].mean()
    out["output_tokens"] = df["output_tokens"].mean()
    out["llm_calls"] = df["llm_calls"].mean()
    return out


def summarize(records: pd.DataFrame, by: Sequence[str] = GROUP) -> pd.DataFrame:
    """Mean and standard deviation of the metrics over the repeated samples.

    The metrics are computed separately for each sample index, then averaged.

    Parameters
    ----------
    records : DataFrame
        Output of ``Evaluator`` or ``Benchmark.run``: one row per problem and sample.
    by : sequence of str, default=("model", "method", "family", "dataset")
        Grouping columns. Add ``"depth"`` for results by reasoning step.

    Returns
    -------
    DataFrame
        One row per group with ``count`` (problems in the group),
        ``n_samples``, each metric as ``<metric>`` (mean) and ``<metric>_std``.
    """
    records = records.assign(
        label=records["label"].astype(str),
        pred=records["pred"].map(lambda v: None if pd.isna(v) else str(v)),
    )
    rows = []
    for keys, g in records.groupby(list(by), sort=True, dropna=False):
        options = tuple(g["options"].iloc[0].split("|"))
        per = pd.DataFrame([run_metrics(s, options) for _, s in g.groupby("sample")])
        row = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        row["count"] = g["uid"].nunique()
        row["n_samples"] = len(per)
        for c in per.columns:
            row[c] = per[c].mean()
            row[f"{c}_std"] = per[c].std(ddof=1) if len(per) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)
