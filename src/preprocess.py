"""Preprocessing steps 1-2 of the base paper (Sec. 4, Fig. 2).

1. Filtering and payload extraction: keep client->server packets using the
   destination port and extract the application-layer (TCP) payload only.
2. Right padding: zero-pad each payload to the maximum observed length (44 bytes).

Steps 3-4 (numerical encoding and min-max scaling) depend on the training fold
and are done in features.py.

Usage:  python -m src.preprocess          (writes data/processed/packets.npz)
"""
import numpy as np
from scapy.all import TCP

from . import config as C
from .dissector import iter_client_packets


def main():
    times, payloads = [], []
    for ts, pkt in iter_client_packets():
        raw = bytes(pkt[TCP].payload)
        if raw:
            times.append(ts)
            payloads.append(raw)
    max_len = max(len(p) for p in payloads)
    X = np.zeros((len(payloads), max_len), dtype=np.uint8)
    for i, p in enumerate(payloads):
        X[i, : len(p)] = np.frombuffer(p, dtype=np.uint8)
    lengths = np.array([len(p) for p in payloads], dtype=np.int16)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.PACKETS_PATH, times=np.array(times, dtype=np.float64), payload=X, lengths=lengths)
    print(f"Saved {len(times)} payloads padded to {max_len} bytes -> {C.PACKETS_PATH}")


if __name__ == "__main__":
    main()
