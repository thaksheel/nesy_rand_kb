import os
import re
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ReportConfig
from .metrics import GROUP, summarize

DETAIL = [
    ("accuracy", "Acc.", True),
    ("balanced_accuracy", "Bal. acc.", True),
    ("f1_macro", "F1 macro", True),
    ("f1_true", "F1 YES", True),
    ("f1_false", "F1 NO", True),
    ("tp", "TP", False),
    ("tn", "TN", False),
    ("fp", "FP", False),
    ("fn", "FN", False),
    ("rmse", "RMSE", False),
    ("mae", "MAE", False),
    ("input_tokens", "In tok.", False),
    ("output_tokens", "Out tok.", False),
    ("llm_calls", "Calls", False),
]


def method_label(name: str) -> str:
    """Readable method name: ``few_shot_cot-k10_random`` becomes ``Few-shot CoT (k=10)``."""
    m = re.match(r"(zero_shot|few_shot)(_cot)?(?:-k(\d+)_(\w+))?$", name)
    if not m:
        return name.replace("_", " ").title()
    base = "Zero-shot" if m.group(1) == "zero_shot" else "Few-shot"
    cot = " CoT" if m.group(2) else ""
    k = (
        f" (k={m.group(3)}{', KATE' if m.group(4) and m.group(4).startswith('kate') else ''})"
        if m.group(3)
        else ""
    )
    return base + cot + k


def method_order(names) -> List[str]:
    """Methods in the order zero-shot, zero-shot CoT, few-shot, few-shot CoT, then NeSy methods."""
    rank = {"zero_shot": 0, "zero_shot_cot": 1, "few_shot": 2, "few_shot_cot": 3}
    return sorted(dict.fromkeys(names), key=lambda n: (rank.get(n.split("-")[0], 4), n))


def tex(s) -> str:
    return re.sub(r"([_&%#$])", r"\\\1", str(s))


class PaperReport:
    """Tables (LaTeX, booktabs) and figures for the paper, built from the records.

    Parameters
    ----------
    cfg : ReportConfig
        Output folder, the method drawn in by-depth figures, figure format and decimals.

    Notes
    -----
    Every table shows mean ± standard deviation over the repeated samples.
    Rates are in percent. Tables need ``\\usepackage{booktabs}`` and
    ``\\usepackage{graphicx}``; each is written to its own ``.tex`` file for ``\\input``.
    """

    def __init__(self, cfg: ReportConfig):
        self.cfg = cfg
        os.makedirs(cfg.out_dir, exist_ok=True)

    def _pm(self, mean: float, std: float, pct: bool = True, bold: bool = False) -> str:
        if pd.isna(mean):
            return "--"
        k = 100 if pct else 1
        d = self.cfg.decimals if pct else 2
        s = (
            f"{mean * k:.{d}f} $\\pm$ {std * k:.{d}f}"
            if not pd.isna(std)
            else f"{mean * k:.{d}f}"
        )
        return f"\\textbf{{{s}}}" if bold else s

    def _num(self, v: float, decimals: int = 1) -> str:
        return "--" if pd.isna(v) else f"{v:,.{decimals}f}"

    def _write(self, name: str, body: str) -> str:
        path = os.path.join(self.cfg.out_dir, f"{name}.tex")
        with open(path, "w") as f:
            f.write(body)
        return path

    def _table(
        self,
        spec: str,
        header: str,
        rows: List[str],
        caption: str,
        label: str,
        wide: Optional[bool] = None,
    ) -> str:
        if wide is None:
            wide = len(spec) > 7
        env = "table*" if wide else "table"
        inner = (
            f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
            + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}"
        )
        if wide:
            inner = "\\resizebox{\\textwidth}{!}{%\n" + inner + "}"
        return f"\\begin{{{env}}}[t]\n\\centering\n\\small\n\\caption{{{caption}}}\\label{{{label}}}\n{inner}\n\\end{{{env}}}\n"

    def table_main(self, s: pd.DataFrame) -> Optional[str]:
        """Accuracy of every model (rows) and method (columns) on each RandKB dataset."""
        s = s[s.family == "randkb"]
        if s.empty:
            return None
        datasets, methods, models = (
            sorted(s.dataset.unique()),
            method_order(s.method),
            list(dict.fromkeys(s.model)),
        )
        top = " & ".join(
            f"\\multicolumn{{{len(methods)}}}{{c}}{{{tex(d.title())}}}"
            for d in datasets
        )
        sub = " & ".join(tex(method_label(m)) for _ in datasets for m in methods)
        rule = " ".join(
            f"\\cmidrule(lr){{{2 + i * len(methods)}-{1 + (i + 1) * len(methods)}}}"
            for i in range(len(datasets))
        )
        header = f" & {top} \\\\\n{rule}\nModel & {sub}"
        best = s.groupby(["dataset", "method"]).accuracy.max()
        rows = []
        for mo in models:
            cells = []
            for d in datasets:
                for me in methods:
                    r = s[(s.model == mo) & (s.dataset == d) & (s.method == me)]
                    if r.empty:
                        cells.append("--")
                        continue
                    r = r.iloc[0]
                    cells.append(
                        self._pm(
                            r.accuracy, r.accuracy_std, bold=r.accuracy == best[(d, me)]
                        )
                    )
            rows.append(f"{tex(mo)} & " + " & ".join(cells) + " \\\\")
        n = s["n_samples"].max()
        return self._write(
            "tab_randkb_main",
            self._table(
                "l" + "c" * len(datasets) * len(methods),
                header,
                rows,
                f"Accuracy (\\%) on RandKB, mean $\\pm$ standard deviation over {n} samples per query. Best per column in bold.",
                "tab:randkb-main",
            ),
        )

    def table_detail(self, s: pd.DataFrame, family: str = "randkb") -> List[str]:
        """Every metric for each model and method, one table per dataset."""
        paths = []
        for d, g in s[s.family == family].groupby("dataset"):
            cols = [(k, h, p) for k, h, p in DETAIL if k in g and g[k].notna().any()]
            header = "Model & Method & " + " & ".join(h for _, h, _ in cols)
            rows = []
            g = g.assign(
                _o=g.method.map({m: i for i, m in enumerate(method_order(g.method))})
            ).sort_values(["model", "_o"], kind="stable")
            for r in g.itertuples():
                cells = [
                    (
                        self._pm(getattr(r, k), getattr(r, f"{k}_std"), pct=True)
                        if p
                        else self._num(
                            getattr(r, k), 2 if k in ("rmse", "mae", "llm_calls") else 1
                        )
                    )
                    for k, _, p in cols
                ]
                rows.append(
                    f"{tex(r.model)} & {tex(method_label(r.method))} & "
                    + " & ".join(cells)
                    + " \\\\"
                )
            paths.append(
                self._write(
                    f"tab_{family}_metrics_{d}",
                    self._table(
                        "ll" + "c" * len(cols),
                        header,
                        rows,
                        f"All metrics on {tex(d)}. Rates in \\%, mean $\\pm$ standard deviation over samples; "
                        "TP/TN/FP/FN, RMSE and MAE (predicted steps vs. gold depth), tokens and LLM calls are means per query.",
                        f"tab:{family}-metrics-{d}",
                    ),
                )
            )
        return paths

    def table_depth(self, sd: pd.DataFrame) -> List[str]:
        """Accuracy by reasoning step for `figure_method`, one table per RandKB dataset."""
        paths = []
        sd = sd[(sd.family == "randkb") & (sd.method == self.cfg.figure_method)]
        for d, g in sd.groupby("dataset"):
            depths = sorted(g.depth.unique())
            counts = g.groupby("depth")["count"].max()
            head = " & ".join(
                ("NO" if k < 0 else str(k)) + f" ({counts[k]})" for k in depths
            )
            rows = []
            for mo, gm in g.groupby("model", sort=False):
                by = gm.set_index("depth")
                cells = [
                    (
                        self._pm(by.accuracy[k], by.accuracy_std[k])
                        if k in by.index
                        else "--"
                    )
                    for k in depths
                ]
                rows.append(f"{tex(mo)} & " + " & ".join(cells) + " \\\\")
            paths.append(
                self._write(
                    f"tab_randkb_depth_{d}",
                    self._table(
                        "l" + "c" * len(depths),
                        "Model & " + head,
                        rows,
                        f"Accuracy (\\%) by reasoning steps on {tex(d)} with {tex(method_label(self.cfg.figure_method))} prompting. "
                        "Column headers give the proof depth and the number of queries; NO = queries that are not derivable.",
                        f"tab:randkb-depth-{d}",
                    ),
                )
            )
        return paths

    def table_baselines(self, s: pd.DataFrame) -> Optional[str]:
        """Accuracy of each model and method on the established benchmarks."""
        g = s[s.family == "baseline"]
        if g.empty:
            return None
        datasets = list(dict.fromkeys(g.dataset))
        best = g.groupby("dataset").accuracy.max()
        rows = []
        g = g.assign(
            _o=g.method.map({m: i for i, m in enumerate(method_order(g.method))})
        ).sort_values(["model", "_o"], kind="stable")
        for (mo, me), gm in g.groupby(["model", "method"], sort=False):
            by = gm.set_index("dataset")
            cells = [
                (
                    self._pm(
                        by.accuracy[d],
                        by.accuracy_std[d],
                        bold=by.accuracy[d] == best[d],
                    )
                    if d in by.index
                    else "--"
                )
                for d in datasets
            ]
            rows.append(
                f"{tex(mo)} & {tex(method_label(me))} & " + " & ".join(cells) + " \\\\"
            )
        return self._write(
            "tab_baselines",
            self._table(
                "ll" + "c" * len(datasets),
                "Model & Method & " + " & ".join(tex(d) for d in datasets),
                rows,
                "Accuracy (\\%) on established benchmarks, mean $\\pm$ standard deviation over samples.",
                "tab:baselines",
                wide=False,
            ),
        )

    def table_cost(self, s: pd.DataFrame) -> Optional[str]:
        """Mean input tokens, output tokens and LLM calls per query, by model and method."""
        if s.empty:
            return None
        g = (
            s.groupby(["model", "method", "family"], sort=False)[
                ["input_tokens", "output_tokens", "llm_calls"]
            ]
            .mean()
            .reset_index()
        )
        rows = [
            f"{tex(r.model)} & {tex(method_label(r.method))} & {tex(r.family)} & {self._num(r.input_tokens, 0)} & "
            f"{self._num(r.output_tokens, 0)} & {self._num(r.llm_calls, 2)} \\\\"
            for r in g.itertuples()
        ]
        return self._write(
            "tab_cost",
            self._table(
                "lllrrr",
                "Model & Method & Data & In tok. & Out tok. & Calls",
                rows,
                "Mean cost per query, averaged over datasets.",
                "tab:cost",
                wide=False,
            ),
        )

    def _save(self, fig, name: str) -> str:
        path = os.path.join(self.cfg.out_dir, f"{name}.{self.cfg.figure_format}")
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return path

    def figure_depth(
        self, sd: pd.DataFrame, metric: str = "accuracy", ylabel: str = "Accuracy (%)"
    ) -> List[str]:
        """Line plot of `metric` by proof depth, one line per model, with a ±1 std band."""
        paths = []
        sd = sd[
            (sd.family == "randkb")
            & (sd.method == self.cfg.figure_method)
            & (sd.depth > 0)
        ]
        for d, g in sd.groupby("dataset"):
            fig, ax = plt.subplots(figsize=(4.8, 3.2))
            for mo, gm in g.groupby("model", sort=False):
                gm = gm.sort_values("depth")
                pct = 1 if metric.endswith("tokens") else 100
                y, e = gm[metric] * pct, gm[f"{metric}_std"].fillna(0) * pct
                ax.plot(gm.depth, y, marker="o", ms=3, label=mo)
                ax.fill_between(gm.depth, y - e, y + e, alpha=0.15)
            ax.xaxis.get_major_locator().set_params(integer=True)
            ax.set_xlabel("Proof depth (reasoning steps)")
            ax.set_ylabel(ylabel)
            if not metric.endswith("tokens"):
                ax.set_ylim(0, 100)
            ax.grid(alpha=0.3)
            ax.legend(frameon=False, fontsize=8)
            ax.set_title(f"{d} · {method_label(self.cfg.figure_method)}", fontsize=9)
            paths.append(self._save(fig, f"fig_{metric}_by_depth_{d}"))
        return paths

    def figure_methods(self, s: pd.DataFrame) -> List[str]:
        """Grouped bars of accuracy by model and method, with ±1 std error bars."""
        paths = []
        for (fam, d), g in s.groupby(["family", "dataset"]):
            models, methods = list(dict.fromkeys(g.model)), method_order(g.method)
            x, w = np.arange(len(models)), 0.8 / max(len(methods), 1)
            fig, ax = plt.subplots(figsize=(1.2 + 1.1 * len(models), 3.2))
            for i, me in enumerate(methods):
                gm = g[g.method == me].set_index("model").reindex(models)
                ax.bar(
                    x + i * w - 0.4 + w / 2,
                    gm.accuracy * 100,
                    w,
                    yerr=gm.accuracy_std * 100,
                    capsize=2,
                    label=method_label(me),
                )
            ax.set_xticks(x, models, rotation=15)
            ax.set_ylabel("Accuracy (%)")
            ax.set_ylim(0, 100)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(frameon=False, fontsize=7, ncol=2)
            ax.set_title(d, fontsize=9)
            paths.append(self._save(fig, f"fig_methods_{d}"))
        return paths

    def build(self, records: pd.DataFrame) -> Dict[str, List[str]]:
        """Write every table and figure.

        Parameters
        ----------
        records : DataFrame
            Output of ``Benchmark.run`` or ``records.csv``.

        Returns
        -------
        dict
            ``{"tables": [...], "figures": [...]}`` with the written paths.
        """
        s = summarize(records)
        sd = summarize(records, GROUP + ("depth",))
        s.to_csv(os.path.join(self.cfg.out_dir, "summary.csv"), index=False)
        sd.to_csv(os.path.join(self.cfg.out_dir, "summary_by_depth.csv"), index=False)
        tables = [
            self.table_main(s),
            *self.table_detail(s, "randkb"),
            *self.table_detail(s, "baseline"),
            *self.table_depth(sd),
            self.table_baselines(s),
            self.table_cost(s),
        ]
        figures = [
            *self.figure_depth(sd),
            *self.figure_depth(sd, "f1_true", "F1 on YES queries (%)"),
            *self.figure_depth(sd, "output_tokens", "Output tokens per query"),
            *self.figure_methods(s),
        ]
        return {"tables": [t for t in tables if t], "figures": figures}
