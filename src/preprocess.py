import os
import re
from typing import Dict, List, Tuple

import pandas as pd

from .config import PreprocessConfig

_QUERY = re.compile(r"^\[(.*?)\]\s*,\s*(YES|NO)\s*,\s*(-?\d+)\.?$")


class DatasetBuilder:
    """Combine the raw per-KB files of each dataset into two CSV files.

    For every dataset it writes

    - ``<dataset>_kbs.csv`` with columns ``kb_id, statement_id, statement, kind``,
      one row per fact or rule;
    - ``<dataset>_queries.csv`` with columns ``kb_id, qid, query, label, depth``,
      one row per query, where ``depth`` is the number of reasoning steps
      at the end of each raw query line.

    Queries keep their ``kb_id``, so each query is still paired with its own KB.

    Parameters
    ----------
    cfg : PreprocessConfig
        Paths, datasets and KB numbers.
    """

    def __init__(self, cfg: PreprocessConfig):
        self.cfg = cfg

    def paths(self, dataset: str) -> Tuple[str, str]:
        """Paths of the combined KB and queries files of `dataset`."""
        out = self.cfg.out_dir
        return os.path.join(out, f"{dataset}_kbs.csv"), os.path.join(
            out, f"{dataset}_queries.csv"
        )

    @staticmethod
    def read_kb(path: str) -> List[str]:
        """Statements of one raw KB file, one per non-empty line."""
        with open(path) as f:
            return [line.strip() for line in f if line.strip()]

    @staticmethod
    def read_queries(path: str) -> List[Tuple[str, str, int]]:
        """``(query, label, depth)`` from lines like ``[p4(a1, a2)], YES, 2.``.

        Returns
        -------
        list of tuple
            Label is ``"True"`` for YES and ``"False"`` for NO.
        """
        rows = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                m = _QUERY.match(line)
                if not m:
                    print(f"Skipping malformed line in {path}: {line}")
                    continue
                q, label, depth = m.groups()
                rows.append((q, "True" if label == "YES" else "False", int(depth)))
        return rows

    def build_dataset(self, dataset: str) -> Tuple[str, str]:
        """Write the two combined files of one dataset and return their paths."""
        kb_path, q_path = self.paths(dataset)
        if (
            not self.cfg.overwrite
            and os.path.exists(kb_path)
            and os.path.exists(q_path)
        ):
            return kb_path, q_path
        kbs, queries = [], []
        for kb in self.cfg.kb_ids:
            fill = dict(raw_dir=self.cfg.raw_dir, dataset=dataset, kb=kb)
            for i, s in enumerate(self.read_kb(self.cfg.kb_template.format(**fill))):
                kbs.append(
                    dict(
                        kb_id=kb,
                        statement_id=i,
                        statement=s,
                        kind="rule" if ":-" in s else "fact",
                    )
                )
            for i, (q, label, depth) in enumerate(
                self.read_queries(self.cfg.queries_template.format(**fill))
            ):
                queries.append(dict(kb_id=kb, qid=i, query=q, label=label, depth=depth))
        os.makedirs(self.cfg.out_dir, exist_ok=True)
        pd.DataFrame(kbs).to_csv(kb_path, index=False)
        pd.DataFrame(queries).to_csv(q_path, index=False)
        return kb_path, q_path

    def build(self) -> Dict[str, Tuple[str, str]]:
        """Build every dataset in the config.

        Returns
        -------
        dict
            ``{dataset: (kbs_csv, queries_csv)}``.
        """
        return {d: self.build_dataset(d) for d in self.cfg.datasets}
