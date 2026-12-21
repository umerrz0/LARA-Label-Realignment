"""Phase 2 main experiment: label-alignment methods x lag scenarios x classifiers.

For every (scenario, fold, noise seed) we build the observer's training log, turn it into
per-packet training labels with one of several alignment methods, train a classifier on
those labels and test it on the held-out fold against the TRUE labels (the test fold is
never touched by the simulated observer).

Alignment methods
  naive       base paper: join each entry to the most recent preceding packet (Sec. 4.1.2)
  shift450    subtract the paper's assumed mean lag (450 ms), join to the nearest packet
  oracle      subtract the TRUE mean lag of the scenario, join to the nearest packet
              (needs knowledge a practitioner does not have; a strong reference)
  lara        ours (src/realign.py); only assumes the lag lies in [0, d_max]

Usage
  python -m src.run_phase2                                  # main grid (XGB, 3 folds x 3 seeds)
  python -m src.run_phase2 --models DT RF SVM KNN --seeds 0 --scenarios L1_paper L3_exgauss N+L1_paper
  python -m src.run_phase2 --ablation                       # LARA ablations (results/ablation.csv)
"""
import argparse
import json
from dataclasses import replace

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder

from . import config as C
from . import data as D
from . import scenarios as S
from .models_classical import make_model
from .realign import LaraConfig, label_quality, lara
from .utils import ResultLog, f1_macro_packet, f1_macro_window, f1_per_class_packet, set_seed, timer

FIELDS = ["scenario", "method", "model", "fold", "seed", "f1_macro", "train_s", "infer_s", "extra"]
METHODS = ["naive", "shift450", "oracle", "lara"]
EVAL_WINDOWS = [5, 10, 15, 20, 45]
ENCODING = {"SVM": "bit", "SVM-CS": "bit", "SVM-RBF": "bit"}   # best encodings from Phase 1


def inner_model():
    """Classifier used inside LARA's EM loop (XGB on byte features, fast and noise-robust)."""
    from xgboost import XGBClassifier
    return XGBClassifier(random_state=C.SEED, n_jobs=-1, tree_method="hist")


def join_nearest(times, tau, ev):
    lab = np.zeros(len(times), dtype=np.int64)
    i = np.clip(np.searchsorted(times, tau), 1, len(times) - 1)
    i = np.where(np.abs(times[i - 1] - tau) <= np.abs(times[i] - tau), i - 1, i)
    lab[i] = ev
    return lab


def window_f1_from_packets(times_te, y_true_te, y_pred_te, W):
    """Per-window macro-F1 (8 events) when windows are labelled by per-packet predictions."""
    t_true, e_true = D.log_from_packet_labels(times_te, y_true_te)
    Y = D.window_targets(times_te, t_true, e_true, W)
    t_pred, e_pred = D.log_from_packet_labels(times_te, y_pred_te)
    Yh = D.window_targets(times_te, t_pred, e_pred, W)
    return f1_macro_window(Y, Yh)


class Fold:
    """Data for one (fold, seed, scenario, split=None): training log and features."""

    def __init__(self, times, payload, y_true, fold, seed, scenario, split=None):
        self.times, self.y_true = times, y_true
        train_segs, (self.ts, self.te) = split or D.split_segments(len(times), fold)
        self.tr = np.concatenate([np.arange(a, b) for a, b in train_segs])
        rng = np.random.default_rng([C.SEED, fold, seed, S.SCENARIOS.index(scenario)])
        taus, evs, lags = [], [], []
        for a, b in train_segs:
            t, e, l = S.training_log(scenario, times[a:b], y_true[a:b], rng)
            taus.append(t); evs.append(e); lags.append(l)
        self.tau, self.ev, self.lag = map(np.concatenate, (taus, evs, lags))
        self.feats = {}
        self.payload = payload

    def X(self, enc):
        if enc not in self.feats:
            F = D.encode(self.payload, enc)
            sc = D.FeatureScaler(enc).fit(F[self.tr])
            self.feats[enc] = (sc.transform(F[self.tr]), sc.transform(F[self.ts:self.te]))
        return self.feats[enc]


def align(method, fd, cfg=None, verbose=False, factory=inner_model):
    t_tr = fd.times[fd.tr]
    info = {}
    if method == "naive":
        lab = D.packet_labels_from_log(t_tr, fd.tau, fd.ev)
    elif method == "shift450":
        lab = join_nearest(t_tr, fd.tau - S.assumed_lag_mean(), fd.ev)
    elif method == "oracle":
        lab = join_nearest(t_tr, fd.tau - float(np.mean(fd.lag)), fd.ev)
    elif method == "lara":
        Xtr, _ = fd.X("byte")
        res = lara(t_tr, Xtr, fd.tau, fd.ev, factory, cfg or LaraConfig(),
                   true_labels=fd.y_true[fd.tr], verbose=verbose)
        lab = res.labels
        h = res.history[-1]
        info = {"lag_est_median": h["lag_median"], "lag_est_mean": h["lag_mean"], "lag_est_std": h["lag_std"],
                "kept": h["kept"], "unambiguous": h["unambiguous"],
                "history": [{k: v for k, v in d.items()} for d in res.history],
                "lag_hist": res.lag_density.round(5).tolist()}
    else:
        raise ValueError(method)
    info.update(label_quality(fd.y_true[fd.tr], lab))
    info["true_lag_mean"] = float(np.mean(fd.lag))
    info["true_lag_std"] = float(np.std(fd.lag))
    info["true_lag_median"] = float(np.median(fd.lag))
    info["n_entries"] = int(len(fd.ev))
    return lab, info


def train_eval(model_name, fd, lab, factory=None):
    enc = ENCODING.get(model_name, "byte")
    Xtr, Xte = fd.X(enc)
    set_seed(C.SEED)
    m = factory() if factory else make_model(model_name)
    le = LabelEncoder().fit(lab)
    if len(le.classes_) == 1:
        from sklearn.dummy import DummyClassifier
        m = DummyClassifier(strategy="prior")
    with timer() as t_fit:
        m.fit(Xtr, le.transform(lab))
    with timer() as t_pred:
        y_hat = le.inverse_transform(m.predict(Xte))
    y_te = fd.y_true[fd.ts:fd.te]
    t_te = fd.times[fd.ts:fd.te]
    out = {"per_class_f1": f1_per_class_packet(y_te, y_hat).round(4).tolist(),
           "confusion": confusion_matrix(y_te, y_hat, labels=list(range(9))).tolist(),
           "window_f1": {W: round(window_f1_from_packets(t_te, y_te, y_hat, W), 5) for W in EVAL_WINDOWS},
           "encoding": enc}
    return f1_macro_packet(y_te, y_hat), t_fit["s"], t_pred["s"], out


def run_main(scenarios, methods, models, folds, seeds, out):
    times, payload = D.load_packets()
    et, ei = D.load_event_log()
    y_true = D.packet_labels_from_log(times, et, ei)
    log = ResultLog(C.RESULTS_DIR / out, FIELDS)
    for sc in scenarios:
        for seed in seeds:
            for fold in folds:
                todo = [(me, mo) for me in methods for mo in models
                        if not log.has(scenario=sc, method=me, model=mo, fold=fold, seed=seed)]
                if not todo:
                    continue
                fd = Fold(times, payload, y_true, fold, seed, sc)
                for me in dict.fromkeys(me for me, _ in todo):
                    if sc == "perfect" and me != "naive":
                        continue          # shared clean-label reference only
                    with timer() as t_al:
                        lab, info = align(me, fd)
                    info["align_s"] = round(t_al["s"], 3)
                    for mo in [mo for m2, mo in todo if m2 == me]:
                        f1, tf, tp, out_ = train_eval(mo, fd, lab)
                        log.add(scenario=sc, method=me, model=mo, fold=fold, seed=seed, f1_macro=f"{f1:.5f}",
                                train_s=f"{tf:.3f}", infer_s=f"{tp:.3f}", extra=json.dumps({**info, **out_}))
                        print(f"[phase2] {sc:13s} {me:8s} {mo:4s} fold {fold} seed {seed}: F1 = {f1:.4f} "
                              f"label-F1 = {info['label_f1']:.4f} (align {t_al['s']:.1f}s)", flush=True)


# --------------------------------------------------------------------------- #
ABLATIONS = {
    "full": {},
    "no_lift": {"_variant": "no_lift"},          # raw posterior + fixed threshold 0.2 (first prototype)
    "no_lag_model": {"learn_lag": False},
    "no_crossfit": {"_variant": "no_crossfit"},
    "no_abstain": {"min_lift": 0.0},
    "one_step": {"n_iter": 1},                    # a single E-step after the soft initialisation
    "dmax_1.0": {"d_max": 1.0}, "dmax_1.5": {"d_max": 1.5}, "dmax_3.0": {"d_max": 3.0}, "dmax_4.0": {"d_max": 4.0},
}


def run_ablation(scenarios, folds, out="ablation.csv"):
    from . import realign as R
    times, payload = D.load_packets()
    et, ei = D.load_event_log()
    y_true = D.packet_labels_from_log(times, et, ei)
    log = ResultLog(C.RESULTS_DIR / out, FIELDS)
    for sc in scenarios:
        for fold in folds:
            fd = None
            for name, kw in ABLATIONS.items():
                if log.has(scenario=sc, method=name, model="XGB", fold=fold, seed=0):
                    continue
                fd = fd or Fold(times, payload, y_true, fold, 0, sc)
                kw = dict(kw)
                variant = kw.pop("_variant", None)
                cfg = replace(LaraConfig(), **kw)
                with timer() as t_al:
                    with R.variant(variant):
                        lab, info = align("lara", fd, cfg)
                info["align_s"] = round(t_al["s"], 3)
                f1, tf, tp, out_ = train_eval("XGB", fd, lab)
                log.add(scenario=sc, method=name, model="XGB", fold=fold, seed=0, f1_macro=f"{f1:.5f}",
                        train_s=f"{tf:.3f}", infer_s=f"{tp:.3f}", extra=json.dumps({**info, **out_}))
                print(f"[ablation] {sc:13s} {name:13s} fold {fold}: F1 = {f1:.4f} label-F1 = {info['label_f1']:.4f}",
                      flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", nargs="+", default=S.SCENARIOS)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--models", nargs="+", default=["XGB"])
    p.add_argument("--folds", nargs="+", type=int, default=list(range(C.N_FOLDS)))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--out", default=None)
    p.add_argument("--ablation", action="store_true")
    a = p.parse_args()
    if a.ablation:
        run_ablation([s for s in a.scenarios if s != "perfect"], a.folds, out=a.out or "ablation.csv")
    else:
        run_main(a.scenarios, a.methods, a.models, a.folds, a.seeds, a.out or "phase2_main.csv")
