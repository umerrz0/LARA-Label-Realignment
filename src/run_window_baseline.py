"""Base-paper remedy for lag (Sec. 4.2): per-window multilabel classification.

Trains XGB (byte features, the best classical lagged-window model in Phase 1) on sliding
windows labelled from each scenario's lagged training log, and evaluates on ALL test
windows against the true events, so that it can be compared with LARA's per-packet
predictions aggregated into the same windows (run_phase2.window_f1_from_packets).

Usage:  python -m src.run_window_baseline [--windows 15 45] [--scenarios ...]
"""
import argparse
import json

import numpy as np

from . import config as C
from . import data as D
from . import scenarios as S
from .models_classical import make_model
from .run_phase2 import Fold
from .utils import ResultLog, f1_macro_window, set_seed, timer

FIELDS = ["scenario", "method", "model", "window", "fold", "seed", "f1_macro", "train_s", "infer_s", "extra"]
TRAIN_CAP = 20000


def run(scenarios, windows, folds, seed, out):
    times, payload = D.load_packets()
    et, ei = D.load_event_log()
    y_true = D.packet_labels_from_log(times, et, ei)
    log = ResultLog(C.RESULTS_DIR / out, FIELDS)
    for sc in scenarios:
        for fold in folds:
            fd = None
            for W in windows:
                if log.has(scenario=sc, method="window", model="XGB", window=W, fold=fold, seed=seed):
                    continue
                fd = fd or Fold(times, payload, y_true, fold, seed, sc)
                F = D.encode(payload, "byte")
                feats = D.FeatureScaler("byte").fit(F[fd.tr]).transform(F)
                train_segs, _ = D.split_segments(len(times), fold)
                starts, Ys = [], []
                for a, b in train_segs:
                    m = (fd.tau >= times[a]) & (fd.tau <= times[b - 1] + 5.0)
                    s, Y = D.segment_windows(times, feats, fd.tau[m], fd.ev[m], a, b, W)
                    starts.append(s); Ys.append(Y)
                starts, Y_tr = np.concatenate(starts), np.concatenate(Ys)
                keep = D.subsample(len(starts), TRAIN_CAP, np.random.default_rng(C.SEED + fold))
                X_tr = D.gather_windows(feats, starts[keep], W)
                Y_tr = Y_tr[keep]
                t_true, e_true = D.log_from_packet_labels(times, y_true)
                s_te, Y_te = D.segment_windows(times, feats, t_true, e_true, fd.ts, fd.te, W)
                X_te = D.gather_windows(feats, s_te, W)
                set_seed(C.SEED)
                model = make_model("XGB", multilabel=True)
                with timer() as t_fit:
                    model.fit(X_tr, Y_tr)
                with timer() as t_pred:
                    Y_hat = np.asarray(model.predict(X_te))
                f1 = f1_macro_window(Y_te, Y_hat)
                log.add(scenario=sc, method="window", model="XGB", window=W, fold=fold, seed=seed,
                        f1_macro=f"{f1:.5f}", train_s=f"{t_fit['s']:.3f}", infer_s=f"{t_pred['s']:.3f}",
                        extra=json.dumps({"n_train": int(len(Y_tr)), "n_test": int(len(Y_te))}))
                print(f"[window-baseline] {sc:13s} W={W:2d} fold {fold}: F1 = {f1:.4f} (fit {t_fit['s']:.0f}s)",
                      flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", nargs="+", default=S.LAGGED)
    p.add_argument("--windows", nargs="+", type=int, default=[15, 45])
    p.add_argument("--folds", nargs="+", type=int, default=list(range(C.N_FOLDS)))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="window_baseline.csv")
    a = p.parse_args()
    run(a.scenarios, a.windows, a.folds, a.seed, a.out)
