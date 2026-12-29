import json
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import DataConfig
from .prompts import BINARY

RANDKB = "RandKB"

DEFAULT_OPTIONS = {
    "LogicNLI": ("True", "False", "Unknown", "Self-contradictory"),
}
"""Answer options, in A, B, C, D order, for benchmarks whose records have no ``options`` key.
Check that the order matches the letters in your LogicNLI file."""


@dataclass
class Example:
    """One problem: a RandKB query or a baseline question.

    Parameters
    ----------
    family : {"randkb", "baseline"}
    dataset : str
        ``"RandKB"`` or the baseline name, e.g. ``"ProntoQA"``.
    kb_id : int
        KB number for RandKB, 0 for baselines.
    qid : int
        Query index inside its KB, or problem index inside a baseline.
    query : str
        The RandKB query atom or the baseline question.
    label : str
        Gold answer, one of `options`.
    depth : int, default=-1
        Reasoning steps of the shortest proof; -1 when there is none or it is unknown.
    context : list of str
        KB statements, or the baseline passage as a single item.
    options : tuple of str, default=("True", "False")
    """

    family: str
    dataset: str
    kb_id: int
    qid: int
    query: str
    label: str
    depth: int = -1
    context: List[str] = field(default_factory=list)
    options: Tuple[str, ...] = BINARY

    @property
    def uid(self) -> str:
        return f"{self.dataset}/{self.kb_id}/{self.qid}"


def build_randkb(cfg: DataConfig) -> Tuple[str, str]:
    """Combine the raw per-KB files into ``kbs.csv`` and ``queries.csv``.

    ``kbs.csv`` has one row per statement (``kb_id, statement_id, statement, kind``)
    and ``queries.csv`` one row per query (``kb_id, qid, query, label, depth``),
    read from raw lines such as ``[p4(a108, a154)], YES, 2.``. Each query keeps
    its ``kb_id``, so it is always prompted with its own KB.

    Parameters
    ----------
    cfg : DataConfig

    Returns
    -------
    kbs_csv, queries_csv : str
        Paths of the two files. Existing files are kept unless ``cfg.rebuild``.
    """
    kb_path = os.path.join(cfg.processed_dir, "kbs.csv")
    q_path = os.path.join(cfg.processed_dir, "queries.csv")
    if not cfg.rebuild and os.path.exists(kb_path) and os.path.exists(q_path):
        return kb_path, q_path
    pattern = re.compile(r"^\[(.*?)\]\s*,\s*(YES|NO)\s*,\s*(-?\d+)\.?$")
    kbs, queries = [], []
    for kb in cfg.kb_ids:
        with open(cfg.kb_template.format(raw_dir=cfg.raw_dir, kb=kb)) as f:
            statements = [line.strip() for line in f if line.strip()]
        for i, s in enumerate(statements):
            kbs.append(
                dict(
                    kb_id=kb,
                    statement_id=i,
                    statement=s,
                    kind="rule" if ":-" in s else "fact",
                )
            )
        with open(cfg.queries_template.format(raw_dir=cfg.raw_dir, kb=kb)) as f:
            lines = [line.strip() for line in f if line.strip()]
        qid = 0
        for line in lines:
            m = pattern.match(line)
            if not m:
                print(f"Skipping malformed query line in KB {kb}: {line}")
                continue
            q, label, depth = m.groups()
            queries.append(
                dict(
                    kb_id=kb,
                    qid=qid,
                    query=q,
                    label="True" if label == "YES" else "False",
                    depth=int(depth),
                )
            )
            qid += 1
    os.makedirs(cfg.processed_dir, exist_ok=True)
    pd.DataFrame(kbs).to_csv(kb_path, index=False)
    pd.DataFrame(queries).to_csv(q_path, index=False)
    return kb_path, q_path


def load_randkb(
    cfg: DataConfig,
    kb_ids: Optional[Sequence[int]] = None,
    limit_per_kb: Optional[int] = None,
) -> List[Example]:
    """Load RandKB from the files written by ``build_randkb``.

    Parameters
    ----------
    cfg : DataConfig
    kb_ids : sequence of int or None, default=None
        KBs to keep. None keeps all.
    limit_per_kb : int or None, default=None
        Keep only the first queries of each KB.

    Returns
    -------
    list of Example
        Queries of the same KB share that KB's statement list as context.
    """
    kbs = pd.read_csv(os.path.join(cfg.processed_dir, "kbs.csv"))
    queries = pd.read_csv(os.path.join(cfg.processed_dir, "queries.csv"))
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
                    "randkb",
                    RANDKB,
                    int(kb_id),
                    int(r.qid),
                    r.query,
                    str(r.label),
                    int(r.depth),
                    context[kb_id],
                    BINARY,
                )
            )
    return out


def load_baseline(
    cfg: DataConfig, name: str, split: Optional[str] = None
) -> List[Example]:
    """Load ProntoQA, ProofWriter or LogicNLI in the Logic-LM / Aristotle JSON format.

    Each record holds ``context``, ``question``, ``options`` such as
    ``["A) True", "B) False", "C) Unknown"]`` and ``answer`` as a letter or
    option text. Records without ``options`` take them from ``DEFAULT_OPTIONS``.

    Parameters
    ----------
    cfg : DataConfig
    name : str
        Benchmark name, used as the dataset name.
    split : str or None, default=None
        File name without ``.json``. None uses ``cfg.baseline_split``.

    Returns
    -------
    list of Example
    """
    with open(
        os.path.join(cfg.baseline_dir, name, f"{split or cfg.baseline_split}.json")
    ) as f:
        records = json.load(f)
    if cfg.baseline_limit is not None:
        records = records[: cfg.baseline_limit]
    out = []
    for i, r in enumerate(records):
        raw = r.get("options") or DEFAULT_OPTIONS.get(name)
        if raw is None:
            raise ValueError(
                f"{name} records have no 'options'; add them to DEFAULT_OPTIONS in data.py."
            )
        options = tuple(re.sub(r"^\s*\(?[A-Za-z]\)\s*", "", o).strip() for o in raw)
        answer = str(r["answer"]).strip()
        if len(answer) == 1 and answer.isalpha():
            label = options[ord(answer.upper()) - ord("A")]
        else:
            label = re.sub(r"^\s*\(?[A-Za-z]\)\s*", "", answer).strip()
        out.append(
            Example(
                "baseline",
                name,
                0,
                i,
                r["question"].strip(),
                label,
                int(r.get("depth", -1)),
                [r["context"].strip()],
                options,
            )
        )
    return out


def split_train_test(
    examples: List[Example], test_frac: float, seed: int = 0
) -> Tuple[List[Example], List[Example]]:
    """Split one dataset into a training and a test part.

    RandKB is split by KB, so no KB appears in both parts and queries of the
    same KB cannot leak answers to each other. Baselines are split by problem.

    Parameters
    ----------
    examples : list of Example
        Examples of a single dataset.
    test_frac : float
        Share of KBs (RandKB) or problems (baselines) held out for testing.
    seed : int, default=0

    Returns
    -------
    train, test : list of Example
    """
    rng = np.random.default_rng(seed)
    if examples and examples[0].family == "randkb":
        kbs = sorted({e.kb_id for e in examples})
        test_kbs = set(
            rng.permutation(kbs)[: max(1, round(test_frac * len(kbs)))].tolist()
        )
        return [e for e in examples if e.kb_id not in test_kbs], [
            e for e in examples if e.kb_id in test_kbs
        ]
    order = rng.permutation(len(examples))
    n_test = max(1, round(test_frac * len(examples)))
    test_idx = set(order[:n_test].tolist())
    return [e for i, e in enumerate(examples) if i not in test_idx], [
        e for i, e in enumerate(examples) if i in test_idx
    ]
