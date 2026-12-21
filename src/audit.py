"""Verify saved experiment grids and packet scores without retraining."""
import csv
import json
from itertools import product

import numpy as np

from . import config as C, data as D, scenarios as S
from .run_phase2 import ABLATIONS, METHODS
from .validation import session_bounds


def packet_scores(matrix):
    cm = np.asarray(matrix)
    if cm.shape != (9, 9) or cm.dtype.kind not in "iu" or (cm < 0).any():
        raise ValueError("Expected a 9 by 9 count matrix")
    return 2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))


def grids():
    folds = range(3)
    extra = ["L3_exgauss", "L5_multi", "N+L1_paper"]
    return {
        "phase2_main": set(product(S.LAGGED, METHODS, ["XGB"], folds, range(3)))
        | set(product(["perfect"], ["naive"], ["XGB"], folds, range(3))),
        "phase2_models": set(product(["L1_paper"] + extra, METHODS, ["RF", "DT", "KNN", "SVM"], folds, [0])),
        "ablation": set(product(extra, ABLATIONS, ["XGB"], folds, [0])),
        "validation": set(product(["L3_exgauss"], METHODS, ["XGB16"], range(5), [0]))
        | set(product(["N+L3_exgauss"], ["full", "uniform", "one_step", "no_abstain"], ["XGB16"], folds, [0])),
        "window_baseline": set(product(S.LAGGED, ["window"], ["XGB"], folds, [0], [15, 45])),
    }


def main():
    times, _ = D.load_packets()
    truth = D.packet_labels_from_log(times, *D.load_event_log())
    sessions = session_bounds(times)
    count = 0
    for name, expected in grids().items():
        with (C.RESULTS_DIR / f"{name}.csv").open() as stream:
            for row in csv.DictReader(stream):
                fold = int(row["fold"])
                key = (row["scenario"], row["method"], row["model"], fold, int(row["seed"]))
                score = float(row["f1_macro"])
                info = json.loads(row["extra"])
                if not 0 <= score <= 1:
                    raise ValueError((name, key, score))
                if name == "window_baseline":
                    expected.remove((*key, int(row["window"])))
                    continue
                expected.remove(key)
                a, b = (sessions[fold] if name == "validation" and key[0] == "L3_exgauss"
                        else D.split_segments(len(times), fold)[1])
                cm = np.asarray(info["confusion"])
                scores = packet_scores(cm)
                if (not np.array_equal(cm.sum(1), np.bincount(truth[a:b], minlength=9))
                        or not np.allclose(scores, info["per_class_f1"], atol=0.00005001, rtol=0)
                        or abs(scores.mean() - score) > 0.000005001):
                    raise ValueError((name, key, scores.mean(), score))
                count += 1
        if expected:
            raise ValueError(f"{name}: missing {len(expected)} rows")
    print(f"Recomputed {count} packet scores. Checked grid and range for 42 window scores.")


if __name__ == "__main__":
    main()
