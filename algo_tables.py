"""The appendix's algorithm-comparison tables, straight from algo_compare.py's
CSVs.

Seven tabulars, in the order the appendix uses them:
    1. EA vs EA+ on regular CBMs          (size +- std, oracle calls)
    2. EA vs EA+ on VLM-CBMs
    3. Runtime cost, regular CBMs         (TopK* vs EA+: calls, seconds)
    4. Runtime cost, VLM-CBMs
    5. Explanation size, regular CBMs     (Act / Wei / Prod / EA+)
    6. Explanation size, VLM-CBMs
    7. Percentage of subset-minimal explanations (two minipages)

Pure aggregation, so these cannot drift from the CSVs. Conventions, all fixed
by matching the published tables digit for digit:
  - std is the population std (ddof=0);
  - the TopK* runtime column reports the ACTIVATION heuristic, whose cost is
    representative -- all three binary-search the same number of times;
  - a cell with no rows prints "--" (CelebA has no attribute groups, so it has
    no group-lasso column).

Output: results/algo_tables.tex.

Usage:
    uv run python algo_tables.py
"""

from __future__ import annotations

import collections
import csv
from pathlib import Path

import numpy as np

from ccbm.tables import write_tex

_HEUR_PATH = Path("results/algo_heuristics.csv")
_GS_PATH = Path("results/algo_growshrink.csv")
_TEX_PATH = Path("results/algo_tables.tex")

# (display name, cell key, repr) -- the appendix's own row order.
_CBM_ROWS = [(r"\CelebA", "celeba", "prob"), (r"\Derm", "derm7pt", "prob"),
             (r"\WBC", "wbcatt", "prob"), (r"\CUB", "cub", "prob")]
_VLM_ROWS = [(r"\LFCBM", "lfcbm_cub_filtered", "sim"),
             (r"\VLGCBM", "vlgcbm_cub_filtered", "sim")]
_HEURS = [("act", r"{\sc Act}"), ("wei", r"{\sc Wei}"), ("prod", r"{\sc Prod}")]
_DASH = "--"


def _load():
    """(heuristic rows, grow-shrink rows), each keyed by (cell, repr, penalty)."""
    heur = collections.defaultdict(lambda: collections.defaultdict(list))
    gs = collections.defaultdict(lambda: collections.defaultdict(list))
    b_of = {}
    for r in csv.DictReader(open(_HEUR_PATH)):
        key = (r["cell"], r["repr"], r["penalty"])
        b_of[key] = int(r["k_total"])
        heur[key][r["algo"]].append(
            (int(r["k"]), float(r["runtime_s"]), int(r["n_oracle_calls"]),
             r["subset_minimal"] == "True"))
    for r in csv.DictReader(open(_GS_PATH)):
        gs[(r["cell"], r["repr"], r["penalty"])][r["variant"]].append(
            (int(r["size"]), float(r["runtime_s"]), int(r["n_oracle_calls"])))
    return heur, gs, b_of


def _round1(x: float) -> str:
    """One decimal, rounding halves up. Python's round-half-even would print
    3.25 as "3.2", which reads as a bug in a table of percentages."""
    return f"{np.floor(x * 10 + 0.5) / 10:.1f}"


def _col(rows, i) -> np.ndarray:
    return np.array([r[i] for r in rows], dtype=float)


def _npm(mean: float, std: float, bold: bool = False) -> str:
    body = rf"\bf {mean:.1f}" if bold else f"{mean:.1f}"
    return rf"\npm{{{body}}}{{{std:.1f}}}"


def _header(group_l: str, group_r: str, sub_l: str, sub_r: str, cols: str) -> list[str]:
    """The shared two-tier header: a penalty pair, then an algorithm pair."""
    return [
        r"        \toprule",
        rf"                        &       & \multicolumn{{4}}{{c}}{{{group_l}}}"
        rf" & \multicolumn{{4}}{{c}}{{{group_r}}} \\",
        r"        \cmidrule(lr){3-6} \cmidrule(lr){7-10}",
        rf"                        &       & \multicolumn{{2}}{{c}}{{{sub_l}}}"
        rf" & \multicolumn{{2}}{{c}}{{{sub_r}}}"
        rf" & \multicolumn{{2}}{{c}}{{{sub_l}}}"
        rf" & \multicolumn{{2}}{{c}}{{{sub_r}}} \\",
        r"        \cmidrule(lr){3-4} \cmidrule(lr){5-6}"
        r" \cmidrule(lr){7-8} \cmidrule(lr){9-10}",
        rf"        {{\sc Dataset}}   & $b$   & {cols} \\",
        r"        \midrule",
    ]


def ea_vs_ea_plus(rows, gs, b_of, kind: str) -> list[str]:
    """Table 1/2: EA against EA+, size and oracle calls, dense | group lasso."""
    out = [r"\begin{tabular}{lccccccccc}"]
    out += _header(kind, rf"{kind} + \GLasso",
                   r"\OriginalExactAlgorithm", r"\OurExactAlgorithm",
                   r"{\sc Size} & {\sc Calls} & {\sc Size} & {\sc Calls}"
                   r" & {\sc Size} & {\sc Calls} & {\sc Size} & {\sc Calls}")
    for name, cell, rep in rows:
        b = b_of.get((cell, rep, "dense"))
        cells = []
        for penalty in ("dense", "glasso"):
            g = gs.get((cell, rep, penalty), {})
            if not g.get("original") or not g.get("improved"):
                cells += [_DASH] * 4
                continue
            o, i = _col(g["original"], 0), _col(g["improved"], 0)
            # Bold EA+ only when it saves at least a whole activation.
            cells += [_npm(o.mean(), o.std()), f"${_col(g['original'], 2).mean():.0f}$",
                      _npm(i.mean(), i.std(), bold=o.mean() - i.mean() >= 1.0),
                      f"${_col(g['improved'], 2).mean():.0f}$"]
        out.append(f"        {name:15s} & ${b}$ & " + " & ".join(cells) + r" \\")
    return out + [r"        \bottomrule", r"\end{tabular}"]


def runtimes(heur, gs, b_of, rows, kind: str) -> list[str]:
    """Table 3/4: what TopK* and EA+ actually cost, dense | group lasso."""
    out = [r"\begin{tabular}{lccccccccc}"]
    out += _header(rf"\sc {kind}", rf"{kind} + \GLasso",
                   r"$\textsc{TopK}^*$", r"\OurExactAlgorithm",
                   r"{\sc Calls} & {\sc Time} & {\sc Calls} & {\sc Time}"
                   r" & {\sc Calls} & {\sc Time} & {\sc Calls} & {\sc Time}")
    for name, cell, rep in rows:
        b = b_of.get((cell, rep, "dense"))
        cells = []
        for penalty in ("dense", "glasso"):
            h = heur.get((cell, rep, penalty), {}).get("act")
            g = gs.get((cell, rep, penalty), {}).get("improved")
            if not h or not g:
                cells += [_DASH] * 4
                continue
            cells += [f"${_col(h, 2).mean():.0f}$", f"${_col(h, 1).mean():.3f}$",
                      f"${_col(g, 2).mean():.0f}$", f"${_col(g, 1).mean():.3f}$"]
        out.append(f"        {name:15s} & ${b}$ & " + " & ".join(cells) + r" \\")
    return out + [r"        \bottomrule", r"\end{tabular}"]


def sizes(heur, gs, rows, kind: str) -> list[str]:
    """Table 5/6: the three heuristics against EA+, smallest in bold."""
    head = " & ".join(lbl for _k, lbl in _HEURS) + r" & \OurExactAlgorithm"
    out = [
        r"\begin{tabular}{lcccccccc}",
        r"        \toprule",
        rf"                        & \multicolumn{{4}}{{c}}{{{{\sc {kind}}}}}"
        rf" & \multicolumn{{4}}{{c}}{{{kind} + \GLasso}} \\",
        r"        \cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        rf"        {{\sc Dataset}}   & {head} & {head} \\",
        r"        \midrule",
    ]
    for name, cell, rep in rows:
        cells = []
        for penalty in ("dense", "glasso"):
            h, g = heur.get((cell, rep, penalty), {}), gs.get((cell, rep, penalty), {})
            if not g.get("improved"):
                cells += [_DASH] * 4
                continue
            series = [(_col(h[k], 0).mean(), _col(h[k], 0).std()) for k, _l in _HEURS]
            series.append((_col(g["improved"], 0).mean(), _col(g["improved"], 0).std()))
            best = min(m for m, _s in series)
            cells += [_npm(m, s, bold=m == best) for m, s in series]
        out.append(f"        {name:15s} & " + " & ".join(cells) + r" \\")
    return out + [r"        \bottomrule", r"\end{tabular}"]


def _minimality_panel(heur, gs, rows, penalty: str) -> list[str]:
    out = [
        r"            \begin{tabular}{lcccc}",
        r"            \toprule",
        r"                            & \multicolumn{3}{c}{\sc TopK} \\",
        r"            \cmidrule(lr){2-4}",
        r"            {\sc Dataset}   & {\sc Act} & {\sc Wei} & {\sc Prod}"
        r"    & \OurExactAlgorithm \\",
        r"            \midrule",
    ]
    totals = collections.defaultdict(list)
    for name, cell, rep in rows:
        h = heur.get((cell, rep, penalty), {})
        if not h or not gs.get((cell, rep, penalty), {}).get("improved"):
            out.append(f"            {name:15s} & " + " & ".join([_DASH] * 4) + r" \\")
            continue
        vals = []
        for k, _l in _HEURS:
            pct = 100.0 * _col(h[k], 3).mean()
            totals[k].append(pct)
            vals.append(f"${pct:.0f}\\%$")
        # EA+ shrinks to a fixpoint, so its output is subset-minimal by
        # construction; stated, not measured.
        totals["gs"].append(100.0)
        out.append(f"            {name:15s} & " + " & ".join(vals) + r" & ${\bf 100}\%$ \\")
    if totals:
        avg = " & ".join(f"${_round1(float(np.mean(totals[k])))}\\%$" for k, _l in _HEURS)
        out += [r"            \midrule",
                f"            {'Average':15s} & {avg} & ${{\\bf 100}}\\%$ \\\\"]
    return out + [r"            \bottomrule", r"            \end{tabular}"]


def minimality(heur, gs, rows) -> list[str]:
    """Table 7: percentage of outputs that are subset-minimal, side by side."""
    out = []
    for i, penalty in enumerate(("dense", "glasso")):
        out += [r"    \begin{minipage}{.5\linewidth}", r"        \centering",
                r"        \scalebox{0.8}{"]
        out += _minimality_panel(heur, gs, rows, penalty)
        out += [r"        }", r"    \end{minipage}" + ("%" if i == 0 else "")]
    return out


def main() -> None:
    for p in (_HEUR_PATH, _GS_PATH):
        if not p.exists():
            raise SystemExit(f"{p} missing -- run algo_compare.py (reproduce.sh Phase 12)")
    heur, gs, b_of = _load()

    blocks = [
        ("tab:extra-ea-vs-ea-plus-cbms", ea_vs_ea_plus(_CBM_ROWS, gs, b_of, "CBM")),
        ("tab:extra-ea-vs-ea-plus-vlmcbms", ea_vs_ea_plus(_VLM_ROWS, gs, b_of, "VLM-CBM")),
        ("tab:extra-runtimes-cbms", runtimes(heur, gs, b_of, _CBM_ROWS, "CBM")),
        ("tab:extra-runtimes-vlmcbms", runtimes(heur, gs, b_of, _VLM_ROWS, "VLM-CBM")),
        ("tab:extra-explanation-size-cbms", sizes(heur, gs, _CBM_ROWS, "CBM")),
        ("tab:extra-explanation-size-vlm-cbms", sizes(heur, gs, _VLM_ROWS, "VLM-CBM")),
        ("tab:extra-percent-sm-axps", minimality(heur, gs, _CBM_ROWS)),
    ]
    lines = []
    for label, block in blocks:
        lines += [f"% === {label} " + "=" * max(0, 60 - len(label)), *block, ""]
    write_tex(_TEX_PATH, lines)


if __name__ == "__main__":
    main()
