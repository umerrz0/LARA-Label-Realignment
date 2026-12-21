"""Experiment 1 - per-packet classification (Sec. 4.1, 4.1.1, 4.1.2; Fig. 3).

7 classical models x {bit, byte} features x {perfect, mislabeled, lagged}
supervision x 3 contiguous folds. Noise and lag are applied to training
labels only; test labels are always the true event log.

Usage:  python -m src.run_per_packet [--models DT XGB] [--supervisions perfect]
"""
import argparse
import json

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder

from . import config as C
from . import data as D
from .models_classical import CLASSICAL_MODELS, make_model
from .utils import ResultLog, f1_macro_packet, f1_per_class_packet, set_seed, timer

FIELDS = ["supervision", "encoding", "model", "fold", "f1_macro", "train_s", "infer_s", "extra"]


def run(models, supervisions, encodings, folds):
    times, payload = D.load_packets()
    ev_t, ev_id = D.load_event_log()
    y_true = D.packet_labels_from_log(times, ev_t, ev_id)
    log = ResultLog(C.RESULTS_DIR / "per_packet.csv", FIELDS)

    for sup in supervisions:
        for enc in encodings:
            feats_all = D.encode(payload, enc)
            for fold in folds:
                train_segs, (ts, te) = D.split_segments(len(times), fold)
                tr_idx = np.concatenate([np.arange(a, b) for a, b in train_segs])
                # training supervision derived from the (possibly corrupted) event log
                rng = np.random.default_rng(C.SEED + 1000 * fold + {"perfect": 0, "mislabeled": 1, "lagged": 2}[sup])
                y_tr = np.concatenate([
                    D.packet_labels_from_log(times[a:b], *D.training_event_log(times[a:b], y_true[a:b], sup, rng))
                    for a, b in train_segs])
                scaler = D.FeatureScaler(enc).fit(feats_all[tr_idx])
                X_tr = scaler.transform(feats_all[tr_idx])
                X_te = scaler.transform(feats_all[ts:te])
                y_te = y_true[ts:te]
                for name in models:
                    if log.has(supervision=sup, encoding=enc, model=name, fold=fold):
                        continue
                    set_seed(C.SEED)
                    model = make_model(name)
                    le = LabelEncoder().fit(y_tr)
                    with timer() as t_fit:
                        model.fit(X_tr, le.transform(y_tr))
                    with timer() as t_pred:
                        y_hat = le.inverse_transform(model.predict(X_te))
                    f1 = f1_macro_packet(y_te, y_hat)
                    extra = {"per_class_f1": f1_per_class_packet(y_te, y_hat).round(4).tolist(),
                             "confusion": confusion_matrix(y_te, y_hat, labels=list(range(9))).tolist()}
                    log.add(supervision=sup, encoding=enc, model=name, fold=fold, f1_macro=f"{f1:.5f}",
                            train_s=f"{t_fit['s']:.3f}", infer_s=f"{t_pred['s']:.3f}", extra=json.dumps(extra))
                    print(f"[per-packet] {sup:10s} {enc:4s} {name:8s} fold {fold}: F1 = {f1:.4f} "
                          f"(fit {t_fit['s']:.1f}s, predict {t_pred['s']:.2f}s)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=CLASSICAL_MODELS)
    p.add_argument("--supervisions", nargs="+", default=D.SUPERVISIONS)
    p.add_argument("--encodings", nargs="+", default=["bit", "byte"])
    p.add_argument("--folds", nargs="+", type=int, default=list(range(C.N_FOLDS)))
    a = p.parse_args()
    run(a.models, a.supervisions, a.encodings, a.folds)
