"""Build every figure and summary table used in the report from results/*.csv.

Usage:  python -m src.make_figures
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import artemis_protocol as ap
from . import config as C
from .models_classical import CLASSICAL_MODELS
from .models_dl import DL_MODELS
from .utils import mean_sd

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
ENC_COLORS = {"bit": "#2a6fdb", "byte": "#e07b39"}
SUP_TITLES = {"perfect": "Perfect supervision", "mislabeled": "Mislabeled supervision", "lagged": "Lagged supervision"}

# Values reported in the base paper (text of Sec. 4-5), for the comparison table.
PAPER = {
    ("per-packet", "perfect"): ("DT (byte) / SVM-CS (bit)", 99.9),
    ("per-packet", "mislabeled"): ("XGB (byte)", 99.0),
    ("per-packet", "lagged"): ("SVM (bit)", 86.8),
    ("window-classical", "lagged"): ("XGB (bit), W=45", 83.6),
    ("window-dl", "lagged"): ("1DCNN-LSTM (byte)", 92.1),
    ("window-dl", "perfect"): ("1DCNN-LSTM", 94.3),
    ("window-dl", "mislabeled"): ("1DCNN-LSTM", 96.2),
}


def summarise(df, keys):
    rows = []
    for k, g in df.groupby(keys):
        m, h = mean_sd(g["f1_macro"] * 100)
        rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), f1_mean=m, f1_sd=h, n_folds=len(g),
                         train_s=g["train_s"].mean(), infer_s=g["infer_s"].mean()))
    return pd.DataFrame(rows)


def fig_per_packet(s):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    x = np.arange(len(CLASSICAL_MODELS))
    for ax, sup in zip(axes, ["perfect", "mislabeled", "lagged"]):
        for j, enc in enumerate(["bit", "byte"]):
            d = s[(s.supervision == sup) & (s.encoding == enc)].set_index("model").reindex(CLASSICAL_MODELS)
            ax.bar(x + (j - 0.5) * 0.38, d.f1_mean, 0.38, yerr=d.f1_sd, capsize=2,
                   color=ENC_COLORS[enc], label=f"{enc} features")
        ax.set_xticks(x, CLASSICAL_MODELS, rotation=45, ha="right")
        ax.set_title(SUP_TITLES[sup])
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Macro F1 (%)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Per-packet event detection on the test folds (mean Â± sample SD over 3 folds)", y=1.02)
    fig.savefig(C.FIGURES_DIR / "fig3_per_packet.png")
    plt.close(fig)


def fig_window(s, models, name, title, ref=None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    cmap = plt.get_cmap("tab10")
    for ax, enc in zip(axes, ["bit", "byte"]):
        for i, m in enumerate(models):
            d = s[(s.encoding == enc) & (s.model == m)].sort_values("window")
            if len(d):
                ax.errorbar(d.window, d.f1_mean, yerr=d.f1_sd, marker="o", ms=3, capsize=2, color=cmap(i), label=m)
        if ref is not None:
            ax.axhline(ref[0], ls="--", color="grey", lw=1)
            ax.text(ax.get_xlim()[0], ref[0] + 1, ref[1], fontsize=7, color="grey")
        ax.set_title(f"{enc} features")
        ax.set_xlabel("Window size (packets)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Macro F1 (%)")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle(title, y=1.02)
    fig.savefig(C.FIGURES_DIR / name)
    plt.close(fig)


def fig_confusion(pp, sup, enc, model, fname):
    rows = pp[(pp.supervision == sup) & (pp.encoding == enc) & (pp.model == model)]
    if rows.empty:
        return
    cm = sum(np.array(json.loads(e)["confusion"]) for e in rows["extra"])
    cmn = cm / cm.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(9), ap.EVENTS, rotation=45, ha="right")
    ax.set_yticks(range(9), ap.EVENTS)
    for i in range(9):
        for j in range(9):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{model} ({enc}), {sup} supervision - summed over 3 test folds", fontsize=8)
    fig.colorbar(im, fraction=0.046)
    fig.savefig(C.FIGURES_DIR / fname)
    plt.close(fig)


def fig_dataset():
    st = json.load(open(C.RESULTS_DIR / "dataset_stats.json"))
    ours = [st["instance_rate_per_min"][e] for e in ap.EVENT_NAMES]
    paper = [ap.PAPER_INSTANCE_RATES[e] for e in ap.EVENT_NAMES]
    x = np.arange(len(ap.EVENT_NAMES))
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(x - 0.2, paper, 0.4, label="Paper (Table 1)", color="#999999")
    ax.bar(x + 0.2, ours, 0.4, label="Our synthetic capture", color="#2a6fdb")
    ax.set_yscale("log")
    ax.set_xticks(x, ap.EVENT_NAMES, rotation=30, ha="right")
    ax.set_ylabel("Instances / minute (log)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(C.FIGURES_DIR / "fig_dataset_rates.png")
    plt.close(fig)


def fig_workflow():
    steps = [
        ("Synthetic Artemis\nsessions (5, 131 min)", "#dbe7fb"),
        ("PCAP capture\n(client + server)", "#dbe7fb"),
        ("Scapy dissector\n-> event log", "#fde3cf"),
        ("Port filter +\npayload extraction", "#e3f1df"),
        ("Right-pad to\n44 bytes", "#e3f1df"),
        ("Bit / byte encoding\n+ min-max scaling", "#e3f1df"),
        ("Observer errors\n(mislabel / lag)", "#fde3cf"),
        ("Per-packet or\nsliding-window samples", "#efe3f7"),
        ("Classical & DL\nmodels", "#efe3f7"),
        ("Macro F1 on\ncontiguous test fold", "#efe3f7"),
    ]
    fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.axis("off")
    n = len(steps)
    for i, (txt, col) in enumerate(steps):
        x = i % 5 * 2.2
        y = 1.3 if i < 5 else 0
        ax.add_patch(plt.Rectangle((x, y), 1.9, 0.9, fc=col, ec="#555555", lw=0.8))
        ax.text(x + 0.95, y + 0.45, txt, ha="center", va="center", fontsize=8)
        if i < n - 1 and i != 4:
            nx = (i + 1) % 5 * 2.2
            ax.annotate("", xy=(nx, y + 0.45), xytext=(x + 1.9, y + 0.45), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("", xy=(0.95, 0.9), xytext=(4 * 2.2 + 0.95, 1.3),
                arrowprops=dict(arrowstyle="->", lw=0.8, connectionstyle="arc3,rad=0.1"))
    ax.set_xlim(-0.1, 11)
    ax.set_ylim(-0.1, 2.3)
    fig.savefig(C.FIGURES_DIR / "fig_workflow.png")
    plt.close(fig)


def fig_preprocessing():
    d = np.load(C.PACKETS_PATH)
    X, lengths = d["payload"], d["lengths"]
    pick = [np.where(lengths == L)[0][0] for L in (28, 32, 36, 44)]
    P = X[pick]
    fig, axes = plt.subplots(2, 1, figsize=(9, 2.8), gridspec_kw={"height_ratios": [1, 1]})
    axes[0].imshow(P, cmap="viridis", aspect="auto", vmin=0, vmax=255)
    axes[0].set_title("Byte features (4 example payloads x 44 bytes, right zero-padded)", fontsize=8)
    axes[1].imshow(np.unpackbits(P, axis=1), cmap="Greys", aspect="auto")
    axes[1].set_title("Bit features (4 x 352)", fontsize=8)
    for a in axes:
        a.set_yticks(range(4), [f"len {lengths[i]}" for i in pick], fontsize=7)
    axes[1].set_xlabel("Feature index")
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig2_preprocessing.png")
    plt.close(fig)


def main():
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    tables = {}
    comparison = []
    fig_dataset()
    fig_workflow()
    fig_preprocessing()

    pp_path = C.RESULTS_DIR / "per_packet.csv"
    if pp_path.exists():
        pp = pd.read_csv(pp_path)
        s = summarise(pp, ["supervision", "encoding", "model"])
        tables["per_packet"] = s
        fig_per_packet(s)
        for sup, enc, m in [("perfect", "byte", "DT"), ("mislabeled", "byte", "XGB"), ("lagged", "bit", "SVM")]:
            fig_confusion(pp, sup, enc, m, f"cm_{sup}_{m}.png")
        for sup in ["perfect", "mislabeled", "lagged"]:
            if not (s.supervision == sup).any():
                continue
            best = s[s.supervision == sup].sort_values("f1_mean").iloc[-1]
            comparison.append(("Per-packet", sup, *PAPER[("per-packet", sup)],
                               f"{best.model} ({best.encoding})", best.f1_mean, best.f1_sd))
        # per-class F1 of the paper's headline per-packet models
        pc = []
        for sup, enc, m in [("perfect", "byte", "DT"), ("mislabeled", "byte", "XGB"), ("lagged", "bit", "SVM")]:
            r = pp[(pp.supervision == sup) & (pp.encoding == enc) & (pp.model == m)]
            if r.empty:
                continue
            f = np.mean([json.loads(e)["per_class_f1"] for e in r["extra"]], axis=0) * 100
            pc.append({"setting": f"{m} ({enc}), {sup}", **{ev: round(v, 1) for ev, v in zip(ap.EVENTS, f)}})
        tables["per_class"] = pd.DataFrame(pc)

    wc_path = C.RESULTS_DIR / "window_classical.csv"
    single_svm = None
    if "per_packet" in tables:
        r = tables["per_packet"]
        r = r[(r.supervision == "lagged") & (r.encoding == "bit") & (r.model == "SVM")]
        if len(r):
            single_svm = (r.f1_mean.iloc[0], "single-packet SVM (bit), lagged")
    if wc_path.exists():
        s = summarise(pd.read_csv(wc_path), ["supervision", "encoding", "model", "window"])
        tables["win_classical"] = s
        fig_window(s[s.supervision == "lagged"], CLASSICAL_MODELS, "fig6_win_classical.png",
                   "Per-window detection, classical models, lagged supervision", single_svm)
        best = s[s.supervision == "lagged"].sort_values("f1_mean").iloc[-1]
        comparison.append(("Per-window classical", "lagged", *PAPER[("window-classical", "lagged")],
                           f"{best.model} ({best.encoding}), W={best.window}", best.f1_mean, best.f1_sd))

    wd_path = C.RESULTS_DIR / "window_dl.csv"
    if wd_path.exists():
        s = summarise(pd.read_csv(wd_path), ["supervision", "encoding", "model", "window"])
        tables["win_dl"] = s
        fig_window(s[s.supervision == "lagged"], DL_MODELS, "fig7_window_dl.png",
                   "Per-window detection, deep learning, lagged supervision", single_svm)
        best = s[s.supervision == "lagged"].sort_values("f1_mean").iloc[-1]
        comparison.append(("Per-window DL", "lagged", *PAPER[("window-dl", "lagged")],
                           f"{best.model} ({best.encoding}), W={best.window}", best.f1_mean, best.f1_sd))
    wdc_path = C.RESULTS_DIR / "window_dl_cond.csv"
    if wdc_path.exists():
        s = summarise(pd.read_csv(wdc_path), ["supervision", "encoding", "model", "window"])
        tables["win_dl_cond"] = s
        for sup in ["perfect", "mislabeled"]:
            d = s[s.supervision == sup]
            if len(d):
                best = d.sort_values("f1_mean").iloc[-1]
                comparison.append(("Per-window DL", sup, *PAPER[("window-dl", sup)],
                                   f"{best.model} ({best.encoding}), W={best.window}", best.f1_mean, best.f1_sd))

    tables["comparison"] = pd.DataFrame(comparison, columns=[
        "task", "supervision", "paper_best_model", "paper_f1", "our_best_model", "our_f1", "our_sd"])
    for k, t in tables.items():
        t.round(3).to_csv(C.RESULTS_DIR / f"tbl_{k}.csv", index=False)
    print(tables["comparison"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
