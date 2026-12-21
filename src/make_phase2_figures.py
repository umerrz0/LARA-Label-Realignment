"""Phase 2 tables and figures (reads results/*.csv, writes results/tbl_p2_*.csv, figures/p2_*.pdf/png).

Usage:  python -m src.make_phase2_figures
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


from . import config as C
from . import data as D
from . import scenarios as S
from .run_phase2 import Fold
from .utils import mean_sd

R, FIG = C.RESULTS_DIR, C.FIGURES_DIR
FIG.mkdir(exist_ok=True)
# Fixed categorical order (validated palette, light mode); colour follows the entity in every figure.
COL = {"lara": "#2a78d6", "naive": "#eb6834", "shift450": "#1baf7a", "oracle": "#eda100", "window": "#e87ba4"}
NAME = {"lara": "LARA (ours)", "naive": "Naive join (base paper)", "shift450": "Shift 450 ms",
        "oracle": "Shift true mean (oracle)", "window": "Window XGB (base paper)"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300})
LAGGED = S.LAGGED


def load(name):
    df = pd.read_csv(R / name)
    df["x"] = df["extra"].apply(json.loads)
    return df


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def fmt(m, h):
    return f"{100 * m:.1f} ± {100 * h:.1f}"


# --------------------------------------------------------------------------- #
def main_table(df):
    rows = []
    for sc in S.SCENARIOS:
        r = {"scenario": S.PRETTY[sc]}
        d = df[df.scenario == sc]
        for me in ["naive", "shift450", "oracle", "lara"]:
            dm = d[d.method == me]
            if sc == "perfect":
                dm = d[d.method == "naive"]
            if dm.empty:
                continue
            m, h = mean_sd(dm.f1_macro)
            r[me] = fmt(m, h)
            r[me + "_mean"] = m
            r[me + "_labelf1"] = dm.x.apply(lambda e: e["label_f1"]).mean()
        if sc != "perfect":
            base = max(["naive", "shift450", "oracle"], key=lambda k: r[k + "_mean"])
            r["best_baseline"] = base
        else:
            r["best_baseline"] = "shared"
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(R / "tbl_p2_main.csv", index=False)
    return t


def lag_table(df):
    rows = []
    for sc in LAGGED:
        d = df[(df.scenario == sc) & (df.method == "lara")]
        x = d.x
        rows.append({"scenario": S.PRETTY[sc],
                     "true_mean_ms": 1000 * x.apply(lambda e: e["true_lag_mean"]).mean(),
                     "est_mean_ms": 1000 * x.apply(lambda e: e["lag_est_mean"]).mean(),
                     "true_median_ms": 1000 * x.apply(lambda e: e["true_lag_median"]).mean(),
                     "est_median_ms": 1000 * x.apply(lambda e: e["lag_est_median"]).mean(),
                     "true_std_ms": 1000 * x.apply(lambda e: e["true_lag_std"]).mean(),
                     "est_std_ms": 1000 * x.apply(lambda e: e["lag_est_std"]).mean(),
                     "kept_pct": 100 * (x.apply(lambda e: e["kept"]) / x.apply(lambda e: e["n_entries"])).mean(),
                     "unamb_pct": 100 * (x.apply(lambda e: e["unambiguous"]) / x.apply(lambda e: e["n_entries"])).mean(),
                     "align_s": x.apply(lambda e: e["align_s"]).mean()})
    t = pd.DataFrame(rows).round(1)
    t.to_csv(R / "tbl_p2_lag.csv", index=False)
    return t


def window_table(df, wb):
    rows = []
    for sc in LAGGED:
        r = {"scenario": S.PRETTY[sc]}
        for W in (15, 45):
            w = wb[(wb.scenario == sc) & (wb.window == W)]
            r[f"window_W{W}"] = fmt(*mean_sd(w.f1_macro)) if len(w) else ""
            for me in ("naive", "lara"):
                d = df[(df.scenario == sc) & (df.method == me) & (df.seed == 0)]
                r[f"{me}_W{W}"] = fmt(*mean_sd(d.x.apply(lambda e: e["window_f1"][str(W)]))) if len(d) else ""
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(R / "tbl_p2_window.csv", index=False)
    return t


def models_table(dm):
    rows = []
    for mo in ["DT", "RF", "SVM", "KNN"]:
        for sc in dm.scenario.unique():
            r = {"model": mo, "scenario": S.PRETTY[sc]}
            for me in ["naive", "shift450", "oracle", "lara"]:
                d = dm[(dm.model == mo) & (dm.scenario == sc) & (dm.method == me)]
                if len(d):
                    r[me] = fmt(*mean_sd(d.f1_macro))
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(R / "tbl_p2_models.csv", index=False)
    return t


def ablation_table(da):
    rows = []
    for name in da.method.unique():
        r = {"variant": name}
        for sc in da.scenario.unique():
            d = da[(da.method == name) & (da.scenario == sc)]
            r[S.PRETTY[sc]] = fmt(*mean_sd(d.f1_macro))
            r[S.PRETTY[sc] + " label"] = f"{100 * d.x.apply(lambda e: e['label_f1']).mean():.1f}"
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(R / "tbl_p2_ablation.csv", index=False)
    return t


# --------------------------------------------------------------------------- #
def fig_main(df):
    fig, ax = plt.subplots(figsize=(7.16, 2.3))
    scs = LAGGED
    meths = ["lara", "naive", "shift450", "oracle"]
    w = 0.19
    for k, me in enumerate(meths):
        ms, hs = [], []
        for sc in scs:
            m, h = mean_sd(df[(df.scenario == sc) & (df.method == me)].f1_macro)
            ms.append(m); hs.append(h)
        x = np.arange(len(scs)) + (k - 1.5) * (w + 0.015)
        ax.bar(x, ms, w, color=COL[me], label=NAME[me], edgecolor="white", linewidth=0.6,
               yerr=hs, error_kw={"elinewidth": 0.7, "capsize": 1.5, "ecolor": INK2})
        if me == "lara":
            for xi, mi in zip(x, ms):
                ax.text(xi, mi + 0.02, f"{100 * mi:.1f}", ha="center", va="bottom", fontsize=6, color=INK)
    perf = mean_sd(df[(df.scenario == "perfect")].f1_macro)[0]
    ax.axhline(perf, color=INK2, lw=0.8, ls="--", label="Perfect labels (upper bound)")
    ax.set_xticks(range(len(scs)), [S.PRETTY[s] for s in scs])
    ax.set_ylabel("Per-packet macro-$F_1$")
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=6.5, handlelength=1.6,
              columnspacing=1.0)
    ax.grid(axis="x", visible=False)
    save(fig, "p2_main")


def fig_window(df, wb):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.0), sharey=True)
    for ax, W in zip(axes, (15, 45)):
        series = [("lara", [mean_sd(df[(df.scenario == s) & (df.method == "lara") & (df.seed == 0)].x.apply(
                      lambda e: e["window_f1"][str(W)])) for s in LAGGED]),
                  ("window", [mean_sd(wb[(wb.scenario == s) & (wb.window == W)].f1_macro) for s in LAGGED]),
                  ("naive", [mean_sd(df[(df.scenario == s) & (df.method == "naive") & (df.seed == 0)].x.apply(
                      lambda e: e["window_f1"][str(W)])) for s in LAGGED])]
        w = 0.26
        for k, (me, v) in enumerate(series):
            x = np.arange(len(LAGGED)) + (k - 1) * (w + 0.02)
            lab = NAME[me] if me != "naive" else "Naive join, per-packet"
            if me == "lara":
                lab = "LARA, per-packet"
            ax.bar(x, [a for a, _ in v], w, yerr=[b for _, b in v], color=COL[me], label=lab, edgecolor="white",
                   linewidth=0.6, error_kw={"elinewidth": 0.7, "capsize": 1.5, "ecolor": INK2})
        ax.set_title(f"Windows of W = {W} packets", fontsize=8, color=INK)
        ax.set_xticks(range(len(LAGGED)), [S.PRETTY[s].split(" ")[0] for s in LAGGED], fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Per-window macro-$F_1$")
    axes[0].legend(ncol=3, loc="upper left", bbox_to_anchor=(0.0, 1.32), fontsize=7)
    save(fig, "p2_window")


def fig_lag(df):
    times, payload = D.load_packets()
    et, ei = D.load_event_log()
    y = D.packet_labels_from_log(times, et, ei)
    scs = ["L1_paper", "L2_highvar", "L3_exgauss", "L4_slow", "L5_multi"]
    fig, axes = plt.subplots(1, len(scs), figsize=(7.16, 1.55), sharey=False)
    for ax, sc in zip(axes, scs):
        fd = Fold(times, payload, y, 0, 0, sc)
        row = df[(df.scenario == sc) & (df.method == "lara") & (df.fold == 0) & (df.seed == 0)].iloc[0]
        dens = np.array(row.x["lag_hist"])
        edges = np.arange(0, 2.0 + 0.025, 0.025)[: len(dens) + 1]
        ax.hist(fd.lag, bins=edges, density=True, color="#c9c8c2", edgecolor="white", linewidth=0.3,
                label="true lag")
        ax.step(edges[:-1] * 1, dens, where="post", color=COL["lara"], lw=1.2, label="LARA estimate")
        ax.axvline(0.45, color=COL["shift450"], lw=0.9, ls="--", label="450 ms assumption")
        ax.set_title(S.PRETTY[sc], fontsize=7.5, color=INK)
        ax.set_xlim(0, 1.6)
        ax.set_xticks([0, 0.5, 1.0, 1.5])
        ax.set_yticks([])
        ax.set_xlabel("lag (s)", fontsize=7)
        ax.grid(False)
    axes[0].set_ylabel("density", fontsize=7)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.55), ncol=3, fontsize=6.5)
    save(fig, "p2_lag")


def fig_convergence(df):
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    marks = ["o", "s", "^", "D", "v", "P", "X"]
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
    for k, sc in enumerate(LAGGED):
        d = df[(df.scenario == sc) & (df.method == "lara")].sort_values(["fold", "seed"])
        H = np.array(d.x.apply(lambda e: [h["label_f1"] for h in e["history"]]).tolist())
        n0 = df[(df.scenario == sc) & (df.method == "naive")].x.apply(lambda e: e["label_f1"]).mean()
        y = np.r_[n0, H.mean(0)]
        ax.plot(np.arange(len(y)), y, marker=marks[k], ms=3.5, lw=1.1, color=cols[k], label=S.PRETTY[sc])
    ax.set_xticks(np.arange(len(y)), ["naive\njoin"] + [f"E{i + 1}" for i in range(len(y) - 1)])
    ax.set_xlabel("LARA E-step")
    ax.set_ylabel("Training-label macro-$F_1$")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=2, fontsize=6, loc="lower right", handlelength=1.5)
    save(fig, "p2_convergence")


def main():
    df = load("phase2_main.csv")
    md = ["# Phase 2 results summary", "",
          "Generated by `python -m src.make_phase2_figures` from `results/*.csv`. "
          "F1 values are percentages, mean ± sample SD. Folds share training data and seeds reuse test packets. Perfect is a shared reference.", ""]
    t = main_table(df)
    md += ["## Per-packet macro-F1 of XGB by alignment method (3 folds x 3 seeds)", "",
           t[["scenario", "naive", "shift450", "oracle", "lara", "best_baseline"]].to_markdown(index=False),
           ""]
    md += ["## Lag recovered by LARA (ms)", "", lag_table(df).to_markdown(index=False), ""]
    fig_main(df)
    fig_convergence(df)
    fig_lag(df)
    if (R / "window_baseline.csv").exists():
        wb = load("window_baseline.csv")
        md += ["## Per-window macro-F1: base-paper window XGB vs LARA aggregated (3 folds, seed 0)", "",
               window_table(df, wb).to_markdown(index=False), ""]
        fig_window(df, wb)
    if (R / "phase2_models.csv").exists():
        md += ["## Other classifiers (per-packet macro-F1, 3 folds, seed 0)", "",
               models_table(load("phase2_models.csv")).to_markdown(index=False), ""]
    if (R / "ablation.csv").exists():
        md += ["## Ablations (XGB, 3 folds, seed 0; '<scenario> label' = training-label macro-F1)", "",
               ablation_table(load("ablation.csv")).to_markdown(index=False), ""]
    (R / "phase2_summary.md").write_text("\n".join(md), encoding="utf8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
