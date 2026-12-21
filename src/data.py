"""Labels, annotation-error simulation, folds, feature encodings and windowing."""
import csv

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from . import artemis_protocol as ap
from . import config as C

SUPERVISIONS = ["perfect", "mislabeled", "lagged"]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_packets():
    d = np.load(C.PACKETS_PATH)
    return d["times"], d["payload"]


def load_event_log():
    times, ids = [], []
    with open(C.EVENT_LOG_PATH) as f:
        for row in csv.DictReader(f):
            times.append(float(row["timestamp"]))
            ids.append(ap.EVENT_ID[row["event"]])
    return np.array(times), np.array(ids, dtype=np.int64)


# --------------------------------------------------------------------------- #
# Joining an event log to packets
# --------------------------------------------------------------------------- #
def packet_labels_from_log(packet_times, event_times, event_ids):
    """Join each event to the most recent preceding packet (Sec. 4.1.2)."""
    labels = np.zeros(len(packet_times), dtype=np.int64)
    idx = np.searchsorted(packet_times, event_times, side="right") - 1
    ok = idx >= 0
    labels[idx[ok]] = event_ids[ok]
    return labels


def log_from_packet_labels(packet_times, labels):
    m = labels > 0
    return packet_times[m], labels[m]


# --------------------------------------------------------------------------- #
# Simulated observer errors (Sec. 3)
# --------------------------------------------------------------------------- #
def simulate_mislabeling(labels, rng):
    """False negatives (5%), confusions (5%) and false positives (2%)."""
    noisy = labels.copy()
    is_event = labels > 0
    u = rng.random(len(labels))
    fn = is_event & (u < C.P_FALSE_NEGATIVE)
    conf = is_event & (u >= C.P_FALSE_NEGATIVE) & (u < C.P_FALSE_NEGATIVE + C.P_CONFUSION)
    fp = (~is_event) & (u < C.P_FALSE_POSITIVE)
    noisy[fn] = 0
    # confusion: a different event (never the same event, never "no event")
    shift = rng.integers(1, ap.N_EVENTS, conf.sum())
    noisy[conf] = (labels[conf] - 1 + shift) % ap.N_EVENTS + 1
    noisy[fp] = rng.integers(1, ap.N_EVENTS + 1, fp.sum())
    return noisy


def simulate_lag(event_times, rng):
    """Observer reaction-time lag dt ~ N(450 ms, (30 ms)^2)."""
    return event_times + rng.normal(C.LAG_MEAN_S, C.LAG_STD_S, len(event_times))


def training_event_log(packet_times, true_labels, supervision, rng):
    """Return (event_times, event_ids) seen by the model during training."""
    if supervision == "perfect":
        return log_from_packet_labels(packet_times, true_labels)
    if supervision == "mislabeled":
        return log_from_packet_labels(packet_times, simulate_mislabeling(true_labels, rng))
    if supervision == "lagged":
        t, e = log_from_packet_labels(packet_times, true_labels)
        return simulate_lag(t, rng), e
    raise ValueError(supervision)


# --------------------------------------------------------------------------- #
# Folds: contiguous, unshuffled (Sec. 3)
# --------------------------------------------------------------------------- #
def contiguous_folds(n, k=C.N_FOLDS):
    bounds = np.linspace(0, n, k + 1).astype(int)
    return [(bounds[i], bounds[i + 1]) for i in range(k)]


def split_segments(n, test_fold, k=C.N_FOLDS):
    """Return (train_segments, test_segment) as lists of (start, end) index ranges."""
    folds = contiguous_folds(n, k)
    train = [f for i, f in enumerate(folds) if i != test_fold]
    return train, folds[test_fold]


# --------------------------------------------------------------------------- #
# Feature encodings (Sec. 4, steps 3-4)
# --------------------------------------------------------------------------- #
def encode(payload, encoding):
    if encoding == "bit":
        return np.unpackbits(payload, axis=1).astype(np.float32)   # already in [0, 1]
    if encoding == "byte":
        return payload.astype(np.float32)
    raise ValueError(encoding)


class FeatureScaler:
    """Min-max scaling fitted on training packets (identity for bit features)."""

    def __init__(self, encoding):
        self.encoding = encoding
        self.scaler = MinMaxScaler() if encoding == "byte" else None

    def fit(self, X):
        if self.scaler is not None:
            self.scaler.fit(X)
        return self

    def transform(self, X):
        if self.scaler is None:
            return X
        return np.clip(self.scaler.transform(X), 0, 1).astype(np.float32)


# --------------------------------------------------------------------------- #
# Per-window targets (Sec. 4.2)
# --------------------------------------------------------------------------- #
def window_targets(packet_times, event_times, event_ids, W):
    """Multilabel targets for all sliding windows of W consecutive packets.

    Window i spans packets [i, i+W-1]; it is annotated with every event whose
    timestamp falls in [t_i, t_{i+W-1}].
    """
    n = len(packet_times)
    n_win = n - W + 1
    if n_win <= 0:
        return np.zeros((0, ap.N_EVENTS), dtype=np.uint8)
    diff = np.zeros((n_win + 1, ap.N_EVENTS), dtype=np.int32)
    first_ge = np.searchsorted(packet_times, event_times, side="left")
    last_le = np.searchsorted(packet_times, event_times, side="right") - 1
    lo = np.clip(first_ge - W + 1, 0, n_win)
    hi = np.clip(last_le + 1, 0, n_win)          # exclusive
    valid = (hi > lo) & (event_ids > 0)
    for l, h, e in zip(lo[valid], hi[valid], event_ids[valid]):
        diff[l, e - 1] += 1
        diff[h, e - 1] -= 1
    return (np.cumsum(diff, axis=0)[:n_win] > 0).astype(np.uint8)


def segment_windows(times, feats, event_times, event_ids, start, end, W):
    """Window start indices (global) and targets for one contiguous segment."""
    t = times[start:end]
    m = (event_times >= t[0] - 1e-9) & (event_times <= t[-1] + 1e-9)
    Y = window_targets(t, event_times[m], event_ids[m], W)
    starts = np.arange(start, start + len(Y))
    return starts, Y


def gather_windows(feats, starts, W, flat=True):
    """Materialise windows: (n, W*F) if flat else (n, W, F)."""
    idx = starts[:, None] + np.arange(W)[None, :]
    X = feats[idx]
    return X.reshape(len(starts), -1) if flat else X


def subsample(n, cap, rng=None, stride=False):
    if n <= cap:
        return np.arange(n)
    if stride:
        return np.linspace(0, n - 1, cap).astype(int)
    return np.sort(rng.choice(n, cap, replace=False))
