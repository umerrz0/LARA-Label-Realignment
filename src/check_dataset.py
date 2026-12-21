"""Sanity checks: dissector event log == generator ground truth; dataset statistics.

Usage:  python -m src.check_dataset
"""
import csv
import json

import numpy as np

from . import artemis_protocol as ap
from . import config as C
from . import data as D
from .utils import save_json


def main():
    times, payload = D.load_packets()
    ev_t, ev_id = D.load_event_log()
    y = D.packet_labels_from_log(times, ev_t, ev_id)
    truth_path = C.RAW_DIR / "generator_truth.csv"
    if not truth_path.exists():
        print("Generator truth unavailable. Checking archived class counts instead.")
        meta = json.loads(C.SESSIONS_PATH.read_text())
        counts = np.bincount(y, minlength=len(ap.EVENTS))
        if dict(zip(ap.EVENTS, counts)) != meta["event_counts"]:
            raise ValueError("Event counts disagree with session metadata")
        print(f"Verified class counts for {len(y)} packets")
        return
    with open(truth_path) as f:
        g = np.array([ap.EVENT_ID[r["event"]] for r in csv.DictReader(f)])
    assert len(g) == len(y), "packet count mismatch"
    agree = float((g == y).mean())
    print(f"Dissector vs generator label agreement: {agree * 100:.3f}% over {len(y)} packets")
    assert agree == 1.0, "dissector disagrees with generator ground truth"

    meta = json.load(open(C.SESSIONS_PATH))
    minutes = meta["duration_min"]
    counts = np.bincount(y, minlength=len(ap.EVENTS))
    gaps = np.diff(times)
    stats = {
        "n_client_packets": int(len(y)),
        "duration_min": minutes,
        "max_payload_bytes": int(payload.shape[1]),
        "payload_length_counts": {int(k): int(v) for k, v in zip(*np.unique(np.load(C.PACKETS_PATH)["lengths"], return_counts=True))},
        "inter_packet_gap_ms": {"mean": float(gaps.mean() * 1e3), "median": float(np.median(gaps) * 1e3)},
        "class_counts": {e: int(c) for e, c in zip(ap.EVENTS, counts)},
        "instance_rate_per_min": {e: float(counts[i + 1] / minutes) for i, e in enumerate(ap.EVENT_NAMES)},
        "paper_instance_rate_per_min": ap.PAPER_INSTANCE_RATES,
        "fold_class_counts": [np.bincount(y[a:b], minlength=9).tolist() for a, b in D.contiguous_folds(len(y))],
    }
    save_json(stats, C.RESULTS_DIR / "dataset_stats.json")
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
