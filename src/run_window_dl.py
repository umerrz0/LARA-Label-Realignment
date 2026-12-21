"""Experiment 3 - per-window classification with deep learning (Sec. 4.2.2; Fig. 7).

Trains the Appendix-B architectures on sliding packet windows. Default is lagged
supervision (Fig. 7); `--supervision perfect|mislabeled` reproduces the extra
1DCNN-LSTM evaluation at the end of Sec. 4.2.2.

Training: Adam (lr 1e-3), batch 256, BCE loss + L1 (1e-5), up to DL_EPOCHS epochs
with early stopping on a 10% validation split of the training windows; a window
is predicted positive for an event when its sigmoid output >= 0.5.

Usage:  python -m src.run_window_dl [--models 1DCNN-LSTM] [--windows 10] [--supervision lagged]
"""
import argparse
import copy

import numpy as np
import torch
from torch import nn

from . import artemis_protocol as ap
from . import config as C
from . import data as D
from .models_dl import DL_MODELS, l1_penalty, make_dl_model, predict_proba
from .run_window_classical import SUP_OFFSET
from .utils import ResultLog, f1_macro_window, set_seed, timer

FIELDS = ["supervision", "encoding", "model", "window", "fold", "f1_macro", "train_s", "infer_s", "extra"]


def fold_windows(times, feats, y_true, sup, fold, W):
    train_segs, (ts, te) = D.split_segments(len(times), fold)
    rng = np.random.default_rng(C.SEED + 1000 * fold + SUP_OFFSET[sup])
    starts, Ys = [], []
    for a, b in train_segs:
        ev_t, ev_id = D.training_event_log(times[a:b], y_true[a:b], sup, rng)
        s, Y = D.segment_windows(times, feats, ev_t, ev_id, a, b, W)
        starts.append(s)
        Ys.append(Y)
    s_tr, Y_tr = np.concatenate(starts), np.concatenate(Ys)
    keep = D.subsample(len(s_tr), C.MAX_TRAIN_WINDOWS_DL, np.random.default_rng(C.SEED + fold))
    s_tr, Y_tr = s_tr[keep], Y_tr[keep]
    true_t, true_id = D.log_from_packet_labels(times, y_true)
    s_te, Y_te = D.segment_windows(times, feats, true_t, true_id, ts, te, W)
    return s_tr, Y_tr, s_te, Y_te


def train(model, feats, s_tr, Y_tr, W, seed):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(s_tr), generator=g)
    n_val = int(len(s_tr) * C.DL_VAL_FRACTION)
    val_i, tr_i = perm[:n_val], perm[n_val:]
    s_all, Y_all = torch.as_tensor(s_tr), torch.as_tensor(Y_tr, dtype=torch.float32)
    offs = torch.arange(W)
    opt = torch.optim.Adam(model.parameters(), lr=C.DL_LR)
    bce = nn.BCEWithLogitsLoss()

    def batch_x(ix):
        return feats[s_all[ix][:, None] + offs[None, :]]

    best, best_state, bad, epochs = float("inf"), None, 0, 0
    for epoch in range(C.DL_EPOCHS):
        model.train()
        order = tr_i[torch.randperm(len(tr_i), generator=g)]
        for i in range(0, len(order), C.DL_BATCH):
            ix = order[i:i + C.DL_BATCH]
            loss = bce(model(batch_x(ix)), Y_all[ix]) + C.DL_L1 * l1_penalty(model)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = sum(bce(model(batch_x(val_i[i:i + 1024])), Y_all[val_i[i:i + 1024]]).item() * len(val_i[i:i + 1024])
                     for i in range(0, len(val_i), 1024)) / max(1, len(val_i))
        epochs = epoch + 1
        if vl < best - 1e-4:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= C.DL_PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return epochs, best


def run(models, windows, encodings, folds, sup, tag):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    times, payload = D.load_packets()
    ev_t, ev_id = D.load_event_log()
    y_true = D.packet_labels_from_log(times, ev_t, ev_id)
    log = ResultLog(C.RESULTS_DIR / f"window_dl{tag}.csv", FIELDS)
    for enc in encodings:
        raw = D.encode(payload, enc)
        for W in windows:
            for fold in folds:
                todo = [m for m in models if not log.has(supervision=sup, encoding=enc, model=m, window=W, fold=fold)]
                if not todo:
                    continue
                train_segs, _ = D.split_segments(len(times), fold)
                tr_idx = np.concatenate([np.arange(a, b) for a, b in train_segs])
                feats_np = D.FeatureScaler(enc).fit(raw[tr_idx]).transform(raw)
                feats = torch.as_tensor(feats_np)
                s_tr, Y_tr, s_te, Y_te = fold_windows(times, feats_np, y_true, sup, fold, W)
                for name in todo:
                    set_seed(C.SEED + fold)
                    model = make_dl_model(name, W, feats.shape[1], ap.N_EVENTS, enc)
                    with timer() as t_fit:
                        epochs, val_loss = train(model, feats, s_tr, Y_tr, W, C.SEED + fold)
                    with timer() as t_pred:
                        P = predict_proba(model, feats, torch.as_tensor(s_te), W)
                    Y_hat = (P >= 0.5).astype(np.uint8)
                    f1 = f1_macro_window(Y_te, Y_hat)
                    log.add(supervision=sup, encoding=enc, model=name, window=W, fold=fold, f1_macro=f"{f1:.5f}",
                            train_s=f"{t_fit['s']:.3f}", infer_s=f"{t_pred['s']:.3f}",
                            extra=f"epochs={epochs};val_loss={val_loss:.4f};n_train={len(Y_tr)};n_test={len(Y_te)}")
                    print(f"[window-dl] {sup} {enc:4s} W={W:2d} {name:10s} fold {fold}: F1 = {f1:.4f} "
                          f"(epochs {epochs}, fit {t_fit['s']:.0f}s, predict {t_pred['s']:.1f}s)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=DL_MODELS)
    p.add_argument("--windows", nargs="+", type=int, default=C.DL_WINDOW_SIZES)
    p.add_argument("--encodings", nargs="+", default=["bit", "byte"])
    p.add_argument("--folds", nargs="+", type=int, default=list(range(C.N_FOLDS)))
    p.add_argument("--supervision", default="lagged")
    p.add_argument("--tag", default="", help="suffix for the results CSV")
    p.add_argument("--best-from-lagged", action="store_true",
                   help="use the (encoding, window) where each model scored best in results/window_dl.csv")
    a = p.parse_args()
    if a.best_from_lagged:
        import pandas as pd
        df = pd.read_csv(C.RESULTS_DIR / "window_dl.csv")
        for m in a.models:
            g = df[(df.model == m) & (df.supervision == "lagged")].groupby(["encoding", "window"]).f1_macro.mean()
            enc, W = g.idxmax()
            print(f"{m}: best lagged setting = {enc} features, W={W} (F1 {g.max():.4f})", flush=True)
            run([m], [int(W)], [enc], a.folds, a.supervision, a.tag)
    else:
        run(a.models, a.windows, a.encodings, a.folds, a.supervision, a.tag)
