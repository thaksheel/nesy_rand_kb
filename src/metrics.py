from typing import Sequence

import numpy as np
import pandas as pd

from .prompts import BINARY

GROUP = ("model", "method", "family", "dataset")


def summarize(records: pd.DataFrame, by: Sequence[str] = GROUP) -> pd.DataFrame:
    """Metrics per group, as mean and standard deviation over the repeated samples.

    The metrics are computed separately on each sample index (sample 0 of
    every query, sample 1 of every query, ...) and then averaged. AUC-ROC is
    the exception: it is computed once per group, see Notes.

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
        - ``tpr``, ``tnr``, ``fpr``, ``fnr`` for True/False problems, with
          ``True`` as the positive class: TP / (TP + FN), TN / (TN + FP),
          FP / (FP + TN) and FN / (TP + FN). An unparsed answer counts as wrong;
        - ``auc_roc`` for True/False problems;
        - ``rmse``, ``mae`` of the reported steps against the gold depth, over
          queries with ``depth > 0`` and a reported step count;
        - ``invalid`` (unparsed answers) and the means per query of
          ``input_tokens``, ``output_tokens``, ``reasoning_tokens``, ``seconds``, ``cost_usd``.

    Notes
    -----
    Rates and AUC-ROC are NaN when a class they need is missing from the
    group, e.g. ``fpr`` in a depth bucket with only provable queries.
    ``f1_<option>`` is NaN when the option is in neither the gold answers nor
    the predictions; ``f1_macro`` averages the options present in the gold answers.

    AUC-ROC uses each query's share of samples that answered True as its
    score, so it needs several samples per query; with one hard answer per
    query it would equal ``balanced_accuracy``. It is computed once per group
    over all samples, so ``auc_roc_std`` is NaN.
    """
    records = records.assign(
        label=records["label"].astype(str),
        pred=records["pred"].map(lambda v: None if pd.isna(v) else str(v)),
    )
    rows = []
    for keys, group in records.groupby(list(by), sort=True, dropna=False):
        options = tuple(group["options"].iloc[0].split("|"))
        binary = tuple(options) == BINARY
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
            if binary:
                pos, neg = gold == "True", gold == "False"
                tp, fn = np.sum(pos & correct), np.sum(pos & ~correct)
                tn, fp = np.sum(neg & correct), np.sum(neg & ~correct)
                m["tpr"] = tp / (tp + fn) if tp + fn else np.nan
                m["fnr"] = fn / (tp + fn) if tp + fn else np.nan
                m["tnr"] = tn / (tn + fp) if tn + fp else np.nan
                m["fpr"] = fp / (tn + fp) if tn + fp else np.nan
            else:
                m.update(tpr=np.nan, fnr=np.nan, tnr=np.nan, fpr=np.nan)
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

        row["auc_roc"] = row["auc_roc_std"] = np.nan
        if binary:
            per_query = (
                group.assign(score=(group["pred"] == "True").astype(float))
                .groupby("uid")
                .agg(score=("score", "mean"), label=("label", "first"))
            )
            y = (per_query["label"] == "True").to_numpy()
            n_pos, n_neg = y.sum(), (~y).sum()
            if n_pos and n_neg:
                ranks = per_query["score"].rank(method="average").to_numpy()
                row["auc_roc"] = (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (
                    n_pos * n_neg
                )
        rows.append(row)
    return pd.DataFrame(rows)
