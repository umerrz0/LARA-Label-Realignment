"""Experiment 2 - per-window classification with classical models (Sec. 4.2.1; Fig. 6).

Sliding windows of W consecutive packets, multilabel targets, trained with
lagged supervision (default) and evaluated against the true event log.
Because a CPU-only machine is used, training windows are randomly subsampled
to MAX_TRAIN_WINDOWS_CLASSICAL and test windows are uniformly strided down to
MAX_TEST_WINDOWS_CLASSICAL per fold (see config.py), and SVM-RBF is not run
by default.

Usage:  python -m src.run_window_classical [--windows 5 10] [--models XGB DT]
"""
import argparse

import numpy as np

from . import config as C
from . import data as D
from .models_classical import CLASSICAL_MODELS, make_model
from .utils import ResultLog, f1_macro_window, set_seed, timer

FIELDS = ["supervision", "encoding", "model", "window", "fold", "f1_macro", "train_s", "infer_s", "extra"]
SUP_OFFSET = {"perfect": 0, "mislabeled": 1, "lagged": 2}


def build_fold(times, feats_raw, y_true, enc, sup, fold, W, train_cap, test_cap, flat=True):
    """Windows (X_tr, Y_tr, X_te, Y_te) for one fold."""
    train_segs, (ts, te) = D.split_segments(len(times), fold)
    rng = np.random.default_rng(C.SEED + 1000 * fold + SUP_OFFSET[sup])
    tr_idx = np.concatenate([np.arange(a, b) for a, b in train_segs])
    scaler = D.FeatureScaler(enc).fit(feats_raw[tr_idx])
    feats = scaler.transform(feats_raw)

    starts, Ys = [], []
    for a, b in train_segs:
        ev_t, ev_id = D.training_event_log(times[a:b], y_true[a:b], sup, rng)
        s, Y = D.segment_windows(times, feats, ev_t, ev_id, a, b, W)
        starts.append(s)
        Ys.append(Y)
    starts, Y_tr = np.concatenate(starts), np.concatenate(Ys)
    keep = D.subsample(len(starts), train_cap, np.random.default_rng(C.SEED + fold))
    starts, Y_tr = starts[keep], Y_tr[keep]

    true_t, true_id = D.log_from_packet_labels(times, y_true)
    s_te, Y_te = D.segment_windows(times, feats, true_t, true_id, ts, te, W)
    keep = D.subsample(len(s_te), test_cap, stride=True)
    s_te, Y_te = s_te[keep], Y_te[keep]
    return (D.gather_windows(feats, starts, W, flat), Y_tr,
            D.gather_windows(feats, s_te, W, flat), Y_te)


def run(models, windows, encodings, folds, sup):
    times, payload = D.load_packets()
    ev_t, ev_id = D.load_event_log()
    y_true = D.packet_labels_from_log(times, ev_t, ev_id)
    log = ResultLog(C.RESULTS_DIR / "window_classical.csv", FIELDS)
    for enc in encodings:
        feats_raw = D.encode(payload, enc)
        for W in windows:
            for fold in folds:
                todo = [m for m in models if not log.has(supervision=sup, encoding=enc, model=m, window=W, fold=fold)]
                if not todo:
                    continue
                X_tr, Y_tr, X_te, Y_te = build_fold(times, feats_raw, y_true, enc, sup, fold, W,
                                                    C.MAX_TRAIN_WINDOWS_CLASSICAL, C.MAX_TEST_WINDOWS_CLASSICAL)
                for name in todo:
                    set_seed(C.SEED)
                    model = make_model(name, multilabel=True)
                    with timer() as t_fit:
                        model.fit(X_tr, Y_tr)
                    with timer() as t_pred:
                        Y_hat = np.asarray(model.predict(X_te))
                    f1 = f1_macro_window(Y_te, Y_hat)
                    log.add(supervision=sup, encoding=enc, model=name, window=W, fold=fold, f1_macro=f"{f1:.5f}",
                            train_s=f"{t_fit['s']:.3f}", infer_s=f"{t_pred['s']:.3f}",
                            extra=f"n_train={len(Y_tr)};n_test={len(Y_te)}")
                    print(f"[window-classical] {sup} {enc:4s} W={W:2d} {name:8s} fold {fold}: F1 = {f1:.4f} "
                          f"(fit {t_fit['s']:.1f}s, predict {t_pred['s']:.1f}s)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # SVM-RBF is excluded by default: a kernel SVM on up to 45 x 352 = 15,840-dimensional
    # windows did not finish in reasonable time on a CPU-only laptop (see README).
    p.add_argument("--models", nargs="+", default=[m for m in CLASSICAL_MODELS if m != "SVM-RBF"])
    p.add_argument("--windows", nargs="+", type=int, default=C.CLASSICAL_WINDOW_SIZES)
    p.add_argument("--encodings", nargs="+", default=["bit", "byte"])
    p.add_argument("--folds", nargs="+", type=int, default=list(range(C.N_FOLDS)))
    p.add_argument("--supervision", default="lagged")
    a = p.parse_args()
    run(a.models, a.windows, a.encodings, a.folds, a.supervision)
