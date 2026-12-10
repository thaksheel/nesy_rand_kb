import json
import os
import re
from typing import List, Optional, Sequence

import pandas as pd

from .utils import BINARY, RANDKB, Example


def load_randkb(
    processed_dir: str,
    kb_ids: Optional[Sequence[int]] = None,
    limit_per_kb: Optional[int] = None,
) -> List[Example]:
    """Load RandKB from the combined files of ``DatasetBuilder``.

    Parameters
    ----------
    processed_dir : str
        Folder with ``kbs.csv`` and ``queries.csv``.
    kb_ids : sequence of int or None, default=None
        KBs to keep. None keeps all.
    limit_per_kb : int or None, default=None
        Keep only the first queries of each KB.

    Returns
    -------
    list of Example
        Every query of a KB shares that KB's statement list as its context.
    """
    kbs = pd.read_csv(os.path.join(processed_dir, "kbs.csv"))
    queries = pd.read_csv(os.path.join(processed_dir, "queries.csv"))
    if kb_ids is not None:
        queries = queries[queries.kb_id.isin(kb_ids)]
    context = {
        k: g.sort_values("statement_id").statement.tolist()
        for k, g in kbs.groupby("kb_id")
    }
    out = []
    for kb_id, g in queries.groupby("kb_id", sort=True):
        g = g.sort_values("qid")
        if limit_per_kb is not None:
            g = g.head(limit_per_kb)
        for r in g.itertuples():
            out.append(
                Example(
                    family="randkb",
                    dataset=RANDKB,
                    kb_id=int(kb_id),
                    qid=int(r.qid),
                    query=r.query,
                    label=str(r.label),
                    depth=int(r.depth),
                    context=context[kb_id],
                    options=BINARY,
                )
            )
    return out


DEFAULT_OPTIONS = {
    "LogicNLI": ("True", "False", "Unknown", "Self-contradictory"),
}
"""Answer options for benchmarks whose records have no ``options`` key, in A, B, C, D order.

PLACEHOLDER: confirm that A-D in your LogicNLI file map to these labels in this order.
"""


def _option_text(opt: str) -> str:
    return re.sub(r"^\s*\(?[A-Za-z]\)\s*", "", opt).strip()


def load_baseline(
    data_dir: str, name: str, split: str = "dev", limit: Optional[int] = None
) -> List[Example]:
    """Load ProntoQA, ProofWriter or LogicNLI in the Logic-LM / Aristotle JSON format.

    Each record holds ``context``, ``question``, ``options`` such as
    ``["A) True", "B) False", "C) Unknown"]`` and ``answer`` as a letter or option text.
    Records without ``options`` (LogicNLI) take them from ``DEFAULT_OPTIONS[name]``.

    Parameters
    ----------
    data_dir : str
        Folder containing ``<name>/<split>.json``.
    name : str
        Benchmark name, used as the dataset name.
    split : str, default="dev"
    limit : int or None, default=None
        Keep only the first `limit` problems.

    Returns
    -------
    list of Example
    """
    with open(os.path.join(data_dir, name, f"{split}.json")) as f:
        records = json.load(f)
    if limit is not None:
        records = records[:limit]
    out = []
    for i, r in enumerate(records):
        raw = r.get("options") or DEFAULT_OPTIONS.get(name)
        if raw is None:
            raise ValueError(
                f"{name} records have no 'options'; add them to DEFAULT_OPTIONS in data.py."
            )
        options = tuple(_option_text(o) for o in raw)
        answer = str(r["answer"]).strip()
        if len(answer) == 1 and answer.isalpha():
            label = options[ord(answer.upper()) - ord("A")]
        else:
            label = _option_text(answer)
        out.append(
            Example(
                family="baseline",
                dataset=name,
                kb_id=0,
                qid=i,
                query=r["question"].strip(),
                label=label,
                depth=int(r.get("depth", -1)),
                context=[r["context"].strip()],
                options=options,
                source_id=str(r.get("id", i)),
            )
        )
    return out
