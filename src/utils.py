"""Shared helpers: metrics, result logging, descriptive statistics."""
import csv
import json
import os
import random
import time
from contextlib import contextmanager

import numpy as np

from sklearn.metrics import f1_score

from . import artemis_protocol as ap


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def f1_macro_packet(y_true, y_pred):
    """Macro F1 over all 9 per-packet classes (8 events + 'No Event')."""
    return f1_score(y_true, y_pred, labels=list(range(len(ap.EVENTS))), average="macro", zero_division=0)


def f1_per_class_packet(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=list(range(len(ap.EVENTS))), average=None, zero_division=0)


def f1_macro_window(Y_true, Y_pred):
    """Macro F1 over the 8 event labels of the multilabel per-window task."""
    return f1_score(Y_true, Y_pred, average="macro", zero_division=0)


def mean_sd(values):
    """Mean and descriptive sample standard deviation."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), 0.0
    h = v.std(ddof=1)
    return float(v.mean()), float(h)


@contextmanager
def timer():
    t = {"s": 0.0}
    t0 = time.perf_counter()
    yield t
    t["s"] = time.perf_counter() - t0


class ResultLog:
    """Append-only CSV so long experiment runs can resume after interruption."""

    def __init__(self, path, fields):
        self.path, self.fields = path, fields
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done = set()
        if path.exists():
            with open(path) as f:
                for row in csv.DictReader(f):
                    self.done.add(self.key(row))
        else:
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fields).writeheader()

    def key(self, row):
        return tuple(str(row[k]) for k in self.fields if k not in ("f1_macro", "train_s", "infer_s", "extra"))

    def has(self, **row):
        return self.key(row) in self.done

    def add(self, **row):
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, self.fields).writerow(row)
        self.done.add(self.key(row))


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
