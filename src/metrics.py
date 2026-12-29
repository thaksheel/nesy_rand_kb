from typing import Sequence

import numpy as np
import pandas as pd

from .prompts import BINARY

GROUP = ("model", "method", "family", "dataset")


def summarize(records: pd.DataFrame, by: Sequence[str] = GROUP) -> pd.DataFrame:
    """Metrics per group, as mean and standard deviation over the repeated samples.

    The metrics are computed separately on each sample index (sample 0 of
    every query, sample 1 of every query, ...) and then averaged.

    Parameters
    ----------
    records : DataFrame
        Output of ``Evaluator.run`` or ``Evaluator.load_records``.
    by : sequence of str, default=("model", "method", "family", "dataset")
        Grouping columns. Add ``"depth"`` for results by reasoning step.

    Returns
    -------
    DataFrame
        One row per group with ``count`` (queries), ``n_samples`` and, for
        each metric, its mean and ``<metric>_std``:

        - ``accuracy``, ``balanced_accuracy``, ``f1_macro`` and ``f1_<option>``;
        - ``tp``, ``tn``, ``fp``, ``fn`` for True/False problems (``True`` is
          positive; an unparsed answer counts as wrong);
        - ``rmse``, ``mae`` of the reported steps against the gold depth, over
          queries with ``depth > 0`` and a reported step count;
        - ``invalid`` (unparsed answers) and the means per query of
          ``input_tokens``, ``output_tokens``, ``reasoning_tokens``, ``seconds``, ``cost_usd``.

    Notes
    -----
    ``f1_<option>`` is NaN when the option is in neither the gold answers nor
    the predictions; ``f1_macro`` averages the options present in the gold answers.
    """
    records = records.assign(
        label=records["label"].astype(str),
        pred=records["pred"].map(lambda v: None if pd.isna(v) else str(v)),
    )
    rows = []
    for keys, group in records.groupby(list(by), sort=True, dropna=False):
        options = tuple(group["options"].iloc[0].split("|"))
        per_sample = []
        for _, df in group.groupby("sample"):
            gold = df["label"].to_numpy(dtype=object)
            pred = df["pred"].fillna("__invalid__").to_numpy(dtype=object)
            correct = gold == pred
            present = [o for o in options if (gold == o).any()]
            m = {
                "accuracy": correct.mean(),
                "balanced_accuracy": np.mean(
                    [correct[gold == o].mean() for o in present]
                ),
            }
            f1s = {}
            for o in options:
                tp = np.sum((gold == o) & (pred == o))
                fp = np.sum((gold != o) & (pred == o))
                fn = np.sum((gold == o) & (pred != o))
                f1s[o] = np.nan if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
                m[f"f1_{o.lower().replace('-', '_')}"] = f1s[o]
            m["f1_macro"] = np.nanmean([f1s[o] for o in present])
            if tuple(options) == BINARY:
                pos, neg = gold == "True", gold == "False"
                m.update(
                    tp=np.sum(pos & correct),
                    fn=np.sum(pos & ~correct),
                    tn=np.sum(neg & correct),
                    fp=np.sum(neg & ~correct),
                )
            else:
                m.update(tp=np.nan, fn=np.nan, tn=np.nan, fp=np.nan)
            known = (df["depth"] > 0) & df["steps"].notna()
            err = (
                df.loc[known, "steps"].astype(float)
                - df.loc[known, "depth"].astype(float)
            ).to_numpy()
            m["rmse"] = float(np.sqrt(np.mean(err**2))) if len(err) else np.nan
            m["mae"] = float(np.mean(np.abs(err))) if len(err) else np.nan
            m["invalid"] = float(df["pred"].isna().sum())
            for col in (
                "input_tokens",
                "output_tokens",
                "reasoning_tokens",
                "seconds",
                "cost_usd",
            ):
                m[col] = pd.to_numeric(df[col], errors="coerce").mean()
            per_sample.append(m)
        per_sample = pd.DataFrame(per_sample).astype(float)
        row = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        row["count"] = group["uid"].nunique()
        row["n_samples"] = len(per_sample)
        for col in per_sample.columns:
            row[col] = per_sample[col].mean()
            row[f"{col}_std"] = (
                per_sample[col].std(ddof=1) if len(per_sample) > 1 else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)
