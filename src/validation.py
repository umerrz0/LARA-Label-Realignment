"""Supplementary session holdouts and matched ablations on synthetic traffic."""
import json

import numpy as np
from xgboost import XGBClassifier

from . import config as C, data as D, run_phase2 as experiment
from .realign import LaraConfig
from .utils import ResultLog


def model():
    return XGBClassifier(n_estimators=16, max_depth=4, n_jobs=4,
                         random_state=C.SEED, tree_method="hist")


def session_bounds(times):
    meta = json.loads(C.SESSIONS_PATH.read_text())
    edges = [s["start_s"] for s in meta["sessions"]]
    bounds = np.r_[np.searchsorted(times, meta["base_epoch"] + np.array(edges)), len(times)]
    if bounds[0] or np.any(np.diff(bounds) <= 0):
        raise ValueError("Session timestamps do not match the capture")
    return list(zip(bounds[:-1], bounds[1:]))


def main():
    times, payload = D.load_packets()
    truth = D.packet_labels_from_log(times, *D.load_event_log())
    sessions = session_bounds(times)
    log = ResultLog(C.RESULTS_DIR / "validation.csv", experiment.FIELDS)
    for scenario, methods in [
        ("L3_exgauss", {"naive": None, "shift450": None, "oracle": None, "lara": LaraConfig()}),
        ("N+L3_exgauss", {"full": LaraConfig(), "uniform": LaraConfig(learn_lag=False),
                          "one_step": LaraConfig(n_iter=1), "no_abstain": LaraConfig(min_lift=0)}),
    ]:
        for k in range(5 if scenario == "L3_exgauss" else 3):
            split = (sessions[:k] + sessions[k+1:], sessions[k]) if scenario == "L3_exgauss" else None
            fd = experiment.Fold(times, payload, truth, k, 0, scenario, split=split)
            for name, cfg in methods.items():
                key = dict(scenario=scenario, method=name, model="XGB16", fold=k, seed=0)
                if log.has(**key):
                    continue
                labels, info = experiment.align("lara" if cfg else name, fd, cfg, factory=model)
                score, fit, infer, metrics = experiment.train_eval("XGB16", fd, labels, factory=model)
                log.add(**key, f1_macro=f"{score:.5f}", train_s=fit, infer_s=infer,
                        extra=json.dumps({**info, **metrics}))
                print(scenario, k, name, score, flush=True)


if __name__ == "__main__":
    main()
