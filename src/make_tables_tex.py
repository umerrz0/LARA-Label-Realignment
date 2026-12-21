"""Write the LaTeX tables of the paper directly from the result CSVs (paper/tables/*.tex).

Usage:  python -m src.make_tables_tex
"""
import json

import numpy as np
import pandas as pd

from . import config as C
from . import scenarios as S
from .utils import mean_sd

R = C.RESULTS_DIR
OUT = C.ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
METH = ["naive", "shift450", "oracle", "lara"]


def load(name):
    df = pd.read_csv(R / name)
    df["x"] = df["extra"].apply(json.loads)
    return df


def cell(v, bold=False, digits=1):
    m, h = mean_sd(v)
    s = f"{100 * m:.{digits}f}{{\\scriptsize$\\pm${100 * h:.{digits}f}}}"
    return f"\\textbf{{{s}}}" if bold else s


def write(name, body):
    (OUT / f"{name}.tex").write_text(body)
    print(f"wrote paper/tables/{name}.tex")


def main_table():
    df = load("phase2_main.csv")
    lines = []
    for sc in S.LAGGED:
        d = df[df.scenario == sc]
        means = {me: d[d.method == me].f1_macro.mean() for me in METH}
        best = max(means, key=means.get)
        cells = [cell(d[d.method == me].f1_macro, bold=(me == best)) for me in METH]
        lab = [f"{100 * d[d.method == me].x.apply(lambda e: e['label_f1']).mean():.0f}" for me in ("naive", "lara")]
        lines.append(f"{S.PRETTY[sc]} & " + " & ".join(cells) + f" & {lab[0]} / {lab[1]} \\\\")
    perf = df[df.scenario == "perfect"].f1_macro
    body = r"""\begin{table*}[t]
\centering
\caption{Per-packet $F_1^{\text{macro}}$ (\%, mean $\pm$ SD over 3 folds $\times$ 3 noise seeds) of XGBoost
trained on labels from each alignment method; tested on true labels. Best per row in bold. Last column:
training-label $F_1^{\text{macro}}$ (\%) of the naive join and of \lara{}. With perfect labels the same model
scores """ + cell(perf) + r""".}
\label{tab:main}
\begin{tabular}{lccccc}
\toprule
Scenario & Naive join~\cite{rodda2024} & Shift 450\,ms & Oracle shift & \lara{} (ours) & Label $F_1$ naive / \lara{} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write("tab_main", body)


def lag_table():
    df = load("phase2_main.csv")
    lines = []
    for sc in S.LAGGED:
        x = df[(df.scenario == sc) & (df.method == "lara")].x
        g = lambda k: 1000 * x.apply(lambda e: e[k]).mean()
        kept = 100 * (x.apply(lambda e: e["kept"]) / x.apply(lambda e: e["n_entries"])).mean()
        lines.append(f"{S.PRETTY[sc]} & {g('true_lag_median'):.0f} / {g('lag_est_median'):.0f} & "
                     f"{g('true_lag_mean'):.0f} / {g('lag_est_mean'):.0f} & {g('true_lag_std'):.0f} / "
                     f"{g('lag_est_std'):.0f} & {kept:.1f} \\\\")
    body = r"""\begin{table}[t]
\centering
\caption{Observer lag recovered by \lara{} (true / estimated, ms, mean over 9 runs) and the share of log
entries it kept (the rest were abstained on).}
\label{tab:lag}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccc}
\toprule
Scenario & Median & Mean & Std & Kept (\%) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write("tab_lag", body)


def window_table():
    df = load("phase2_main.csv")
    wb = load("window_baseline.csv")
    lines = []
    for sc in S.LAGGED:
        row = [S.PRETTY[sc]]
        for W in (15, 45):
            w = wb[(wb.scenario == sc) & (wb.window == W)].f1_macro
            l = df[(df.scenario == sc) & (df.method == "lara") & (df.seed == 0)].x.apply(
                lambda e: e["window_f1"][str(W)])
            row += [cell(w, bold=w.mean() > l.mean()), cell(l, bold=l.mean() >= w.mean())]
        lines.append(" & ".join(row) + r" \\")
    body = r"""\begin{table}[t]
\centering
\caption{Per-window $F_1^{\text{macro}}$ (\%, 3 folds, seed 0): the base paper's window remedy
(multilabel XGBoost on lagged window labels) vs.\ \lara{}'s per-packet predictions aggregated into the same
windows. All test windows are scored.}
\label{tab:window}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{$W=15$} & \multicolumn{2}{c}{$W=45$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Scenario & Window~\cite{rodda2024} & \lara{} & Window~\cite{rodda2024} & \lara{} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write("tab_window", body)


def models_table():
    dm = load("phase2_models.csv")
    scs = [s for s in S.LAGGED if s in set(dm.scenario)]
    lines = []
    for mo in ["DT", "RF", "SVM", "KNN"]:
        for k, sc in enumerate(scs):
            d = dm[(dm.model == mo) & (dm.scenario == sc)]
            means = {me: d[d.method == me].f1_macro.mean() for me in METH}
            best = max(means, key=means.get)
            first = f"\\multirow{{{len(scs)}}}{{*}}{{{mo}}}" if k == 0 else ""
            lines.append(f"{first} & {S.PRETTY[sc]} & " +
                         " & ".join(f"{100 * means[me]:.1f}" if me != best else f"\\textbf{{{100 * means[me]:.1f}}}"
                                    for me in METH) + r" \\")
        lines.append(r"\midrule")
    lines = lines[:-1]
    body = r"""\begin{table}[t]
\centering
\caption{\lara{} labels with other classifiers from the base paper (per-packet $F_1^{\text{macro}}$, \%,
mean over 3 folds, seed 0). SVM uses bit features, the others byte features.}
\label{tab:models}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llcccc}
\toprule
Model & Scenario & Naive & Shift 450 & Oracle & \lara{} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write("tab_models", body)


ABL_NAMES = {"full": r"\lara{} (full)", "no_lift": "raw posteriors, no lift",
             "no_lag_model": r"uniform lag prior (no $\hat\pi$)", "no_crossfit": "in-sample posteriors",
             "no_abstain": "no abstention", "one_step": "one E-step only",
             "dmax_1.0": r"$d_{\max}=1.0$\,s", "dmax_1.5": r"$d_{\max}=1.5$\,s",
             "dmax_3.0": r"$d_{\max}=3.0$\,s", "dmax_4.0": r"$d_{\max}=4.0$\,s"}


def ablation_table():
    da = load("ablation.csv")
    scs = [s for s in S.LAGGED if s in set(da.scenario)]
    lines = []
    for name, pretty in ABL_NAMES.items():
        if name not in set(da.method):
            continue
        row = [pretty]
        for sc in scs:
            d = da[(da.method == name) & (da.scenario == sc)]
            lf = 100 * d.x.apply(lambda e: e["label_f1"]).mean()
            row.append(f"{100 * d.f1_macro.mean():.1f} ({lf:.0f})")
        lines.append(" & ".join(row) + r" \\")
        if name in ("one_step",):
            lines.append(r"\midrule")
    body = r"""\begin{table}[t]
\centering
\caption{Ablations (XGBoost, 3 folds, seed 0): test per-packet $F_1^{\text{macro}}$ (\%) and, in
parentheses, training-label $F_1^{\text{macro}}$ (\%).}
\label{tab:ablation}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{l""" + "c" * len(scs) + r"""}
\toprule
Variant & """ + " & ".join(S.PRETTY[s] for s in scs) + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write("tab_ablation", body)


def compare_table():
    """Base paper vs Phase 1 vs Phase 2 under the base paper's lag model (L1)."""
    df = load("phase2_main.csv")
    wb = load("window_baseline.csv")
    pp = cell(df[(df.scenario == "L1_paper") & (df.method == "lara")].f1_macro)
    w45 = cell(df[(df.scenario == "L1_paper") & (df.method == "lara") & (df.seed == 0)].x.apply(
        lambda e: e["window_f1"]["45"]))
    wbase = cell(wb[(wb.scenario == "L1_paper") & (wb.window == 45)].f1_macro)
    nl1 = cell(df[(df.scenario == "N+L1_paper") & (df.method == "lara")].f1_macro)
    # Base-paper and Phase 1 values: rodda2024 Sec. 4 and Phase 1 results/tbl_comparison.csv
    body = r"""\begin{table}[t]
\centering
\caption{Lagged-supervision results next to the base paper ($F_1^{\text{macro}}$, \%). The base paper uses
the authors' Artemis capture; Phases 1 and 2 use our synthetic replica, so only the Phase 1 vs.\ Phase 2
comparison is on identical data. Phase 2 = \lara{} + XGBoost, except $^\dagger$: the base paper's window
method re-run with 20k training windows.}
\label{tab:compare}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccc}
\toprule
L1 lag $\mathcal{N}(450,30^2)$ & Base~\cite{rodda2024} & Phase 1 & Phase 2 \\
\midrule
Per packet & 86.8 & 60.1 & """ + pp + r""" \\
Per window ($W{=}45$) & 83.6 & 52.6 & """ + w45 + r""" \\
Per window, deep & 92.1 & 45.8 & -- \\
Window XGB$^\dagger$ ($W{=}45$) & -- & -- & """ + wbase + r""" \\
N+L1, per packet & -- & -- & """ + nl1 + r""" \\
\bottomrule
\end{tabular}
\end{table}
"""
    write("tab_compare", body)


def main():
    main_table()
    if (R / "window_baseline.csv").exists():
        compare_table()
    lag_table()
    for f, fn in (("window_baseline.csv", window_table), ("phase2_models.csv", models_table),
                  ("ablation.csv", ablation_table)):
        if (R / f).exists() and len(pd.read_csv(R / f)):
            fn()


if __name__ == "__main__":
    main()
