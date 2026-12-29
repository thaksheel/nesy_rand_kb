import os
import re
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import GROUP, summarize


def label(name) -> str:
    """Readable name for a method (``few_shot_cot-k10_random`` becomes ``Few-shot CoT (k=10)``) or a depth."""
    if isinstance(name, (int, float, np.integer, np.floating)) and not isinstance(
        name, bool
    ):
        return "NO" if name < 0 else str(int(name))
    m = re.match(r"(zero_shot|few_shot)(_cot)?(?:-k(\d+)_(\w+))?$", str(name))
    if not m:
        return str(name)
    kate = ", KATE" if m.group(4) == "kate" else ""
    return (
        ("Zero-shot" if m.group(1) == "zero_shot" else "Few-shot")
        + (" CoT" if m.group(2) else "")
        + (f" (k={m.group(3)}{kate})" if m.group(3) else "")
    )


class Report:
    """Excel workbooks, LaTeX tables (booktabs) and figures for the paper.

    Parameters
    ----------
    out_dir : str
        Folder for every file written.
    decimals : int, default=1
        Decimals for percentages.
    figure_format : str, default="pdf"
    """

    def __init__(self, out_dir: str, decimals: int = 1, figure_format: str = "pdf"):
        self.out_dir = out_dir
        self.decimals = decimals
        self.figure_format = figure_format
        os.makedirs(out_dir, exist_ok=True)

    def excel(self, records: pd.DataFrame, name: str = "results") -> str:
        """Write ``<name>.xlsx`` with the sheets ``summary``, ``by_depth`` and ``records``.

        Returns
        -------
        str
            Path of the workbook.
        """
        path = os.path.join(self.out_dir, f"{name}.xlsx")
        with pd.ExcelWriter(path) as xl:
            summarize(records).to_excel(xl, sheet_name="summary", index=False)
            randkb = records[records["family"] == "randkb"]
            if len(randkb):
                summarize(randkb, GROUP + ("depth",)).to_excel(
                    xl, sheet_name="by_depth", index=False
                )
            records.drop(columns=["response"], errors="ignore").to_excel(
                xl, sheet_name="records", index=False
            )
        return path

    def table(
        self,
        summary: pd.DataFrame,
        rows: str,
        cols: str,
        name: str,
        caption: str,
        value: str = "accuracy",
        bold_best: bool = True,
    ) -> pd.DataFrame:
        """Pivot one metric into a LaTeX table of mean ± std, written to ``<name>.tex``.

        Parameters
        ----------
        summary : DataFrame
            Output of ``summarize``, filtered to what the table should show.
        rows, cols : str
            Columns of `summary` for the table rows and columns, e.g.
            ``"model"`` and ``"dataset"``, or ``"model"`` and ``"depth"``.
        name : str
            File name without extension; also used in the LaTeX label.
        caption : str
        value : str, default="accuracy"
            Metric to show. Rates are printed in percent.
        bold_best : bool, default=True
            Bold the highest value of each column.

        Returns
        -------
        DataFrame
            The table as printed, also saved as ``<name>.csv``.
        """
        pct = value not in (
            "rmse",
            "mae",
            "input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "seconds",
            "cost_usd",
            "invalid",
        )
        k, d = (100, self.decimals) if pct else (1, 2)

        def order(col):
            keys = list(dict.fromkeys(summary[col]))
            if col == "depth":
                return sorted(keys)
            if col == "method":
                rank = {
                    "zero_shot": 0,
                    "zero_shot_cot": 1,
                    "few_shot": 2,
                    "few_shot_cot": 3,
                }
                return sorted(keys, key=lambda m: rank.get(m.split("-")[0], 4))
            if col == "dataset":
                return sorted(keys, key=lambda d: d != "RandKB")
            return keys

        row_keys, col_keys = order(rows), order(cols)
        best = summary.groupby(cols)[value].max()
        cells, plain = {}, {}
        for r in row_keys:
            for c in col_keys:
                hit = summary[(summary[rows] == r) & (summary[cols] == c)]
                if hit.empty or pd.isna(hit[value].iloc[0]):
                    cells[(r, c)] = plain[(r, c)] = "--"
                    continue
                mean, std = hit[value].iloc[0], hit[f"{value}_std"].iloc[0]
                plain[(r, c)] = f"{mean * k:.{d}f} ± {std * k:.{d}f}"
                text = f"{mean * k:.{d}f} $\\pm$ {std * k:.{d}f}"
                cells[(r, c)] = (
                    f"\\textbf{{{text}}}" if bold_best and mean == best[c] else text
                )
        head = []
        for c in col_keys:
            h = label(c)
            if cols == "depth":
                h += f" ({int(summary.loc[summary[cols] == c, 'count'].max())})"
            head.append(h)
        esc = lambda s: re.sub(r"([_&%#])", r"\\\1", str(s))
        lines = [
            f"{esc(rows.replace('_', ' ').title())} & "
            + " & ".join(esc(h) for h in head)
            + " \\\\",
            "\\midrule",
        ]
        for r in row_keys:
            lines.append(
                f"{esc(label(r))} & "
                + " & ".join(cells[(r, c)] for c in col_keys)
                + " \\\\"
            )
        spec = "l" + "c" * len(col_keys)
        body = (
            f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n"
            + "\n".join(lines)
            + "\n\\bottomrule\n\\end{tabular}"
        )
        env = "table*" if len(col_keys) > 5 else "table"
        if len(col_keys) > 5:
            body = "\\resizebox{\\textwidth}{!}{%\n" + body + "}"
        tex = f"\\begin{{{env}}}[t]\n\\centering\n\\small\n\\caption{{{caption}}}\\label{{tab:{name}}}\n{body}\n\\end{{{env}}}\n"
        with open(os.path.join(self.out_dir, f"{name}.tex"), "w") as f:
            f.write(tex)
        out = pd.DataFrame(
            [[plain[(r, c)] for c in col_keys] for r in row_keys],
            index=[label(r) for r in row_keys],
            columns=head,
        )
        out.to_csv(os.path.join(self.out_dir, f"{name}.csv"))
        return out

    def depth_figure(
        self,
        summary_depth: pd.DataFrame,
        series: str,
        name: str,
        title: str = "",
        metric: str = "accuracy",
        ylabel: str = "Accuracy (%)",
    ) -> str:
        """Line plot of `metric` by proof depth, one line per `series` value, with a ±1 std band.

        Queries that are not derivable (depth -1) are left out.

        Parameters
        ----------
        summary_depth : DataFrame
            Output of ``summarize(..., by=GROUP + ("depth",))``, filtered to RandKB.
        series : str
            Column that defines the lines, e.g. ``"model"`` or ``"method"``.
        name : str
            File name without extension.
        title : str, default=""
        metric : str, default="accuracy"
        ylabel : str, default="Accuracy (%)"

        Returns
        -------
        str
            Path of the figure.
        """
        df = summary_depth[summary_depth["depth"] > 0]
        pct = 1 if metric.endswith(("tokens", "seconds")) else 100
        fig, ax = plt.subplots(figsize=(5, 3.3))
        for key, g in df.groupby(series, sort=False):
            g = g.sort_values("depth")
            y, e = g[metric] * pct, g[f"{metric}_std"].fillna(0) * pct
            ax.plot(g["depth"], y, marker="o", ms=3, label=label(key))
            ax.fill_between(g["depth"], y - e, y + e, alpha=0.15)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.set_xlabel("Proof depth (reasoning steps)")
        ax.set_ylabel(ylabel)
        if pct == 100:
            ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=7)
        if title:
            ax.set_title(title, fontsize=9)
        fig.tight_layout()
        path = os.path.join(self.out_dir, f"{name}.{self.figure_format}")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return path

    def cost_table(
        self, records: pd.DataFrame, name: str = "tab_cost", by: Optional[list] = None
    ) -> pd.DataFrame:
        """Performance and cost per model and method, over every dataset in `records`.

        Columns: accuracy on RandKB, mean accuracy over the baselines, answers,
        mean input, output and reasoning tokens per call, mean seconds per call,
        total hours and total cost in USD (when prices are set in ``ModelConfig``).
        Written to ``<name>.tex`` and ``<name>.csv``.

        Parameters
        ----------
        records : DataFrame
            Records of one or several experiments.
        name : str, default="tab_cost"
        by : list of str or None, default=None
            Grouping; None uses ``["model", "method"]``.

        Returns
        -------
        DataFrame
        """
        by = by or ["model", "method"]
        s = summarize(records, list(dict.fromkeys(by + ["family", "dataset"])))
        acc = s.pivot_table(
            index=by, columns="family", values="accuracy", aggfunc="mean"
        )
        num = records.assign(
            **{
                c: pd.to_numeric(records[c], errors="coerce")
                for c in (
                    "input_tokens",
                    "output_tokens",
                    "reasoning_tokens",
                    "seconds",
                    "cost_usd",
                )
            }
        )
        g = num.groupby(by, sort=False)
        out = pd.DataFrame(
            {
                "RandKB acc. (%)": acc.get("randkb", pd.Series(dtype=float)) * 100,
                "Baselines acc. (%)": acc.get("baseline", pd.Series(dtype=float)) * 100,
                "Answers": g.size(),
                "In tok.": g["input_tokens"].mean(),
                "Out tok.": g["output_tokens"].mean(),
                "Reasoning tok.": g["reasoning_tokens"].mean(),
                "Sec. / call": g["seconds"].mean(),
                "Total hours": g["seconds"].sum() / 3600,
                "Total USD": g["cost_usd"].sum(min_count=1),
            }
        ).reindex(g.size().index)
        out.to_csv(os.path.join(self.out_dir, f"{name}.csv"))
        fmt = {
            "Answers": "{:,.0f}",
            "In tok.": "{:,.0f}",
            "Out tok.": "{:,.0f}",
            "Reasoning tok.": "{:,.0f}",
            "Sec. / call": "{:.2f}",
            "Total hours": "{:.2f}",
            "Total USD": "{:.2f}",
        }
        esc = lambda s: re.sub(r"([_&%#])", r"\\\1", str(s))
        lines = [
            " & ".join(esc(b.title()) for b in by)
            + " & "
            + " & ".join(esc(c) for c in out.columns)
            + " \\\\",
            "\\midrule",
        ]
        for idx, r in out.iterrows():
            idx = idx if isinstance(idx, tuple) else (idx,)
            vals = [
                "--" if pd.isna(v) else fmt.get(c, "{:.1f}").format(v)
                for c, v in r.items()
            ]
            lines.append(
                " & ".join(esc(label(i)) for i in idx)
                + " & "
                + " & ".join(vals)
                + " \\\\"
            )
        spec = "l" * len(by) + "r" * len(out.columns)
        tex = (
            "\\begin{table*}[t]\n\\centering\n\\small\n\\caption{Performance and cost per model and method. "
            "Tokens and seconds are means per call.}\\label{tab:"
            + name
            + "}\n\\resizebox{\\textwidth}{!}{%\n"
            f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n"
            + "\n".join(lines)
            + "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n"
        )
        with open(os.path.join(self.out_dir, f"{name}.tex"), "w") as f:
            f.write(tex)
        return out
