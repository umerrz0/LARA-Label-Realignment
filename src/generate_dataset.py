"""Generate a synthetic Artemis network capture (stand-in for the paper's dataset).

The base paper's Artemis capture could not be obtained, so this script simulates
five Artemis bridge sessions (~131 min in total) and writes:

  data/raw/artemis_capture.pcap   Ethernet/IPv4/TCP capture of client and server traffic
  data/raw/sessions.json          session boundaries and generator statistics
  data/raw/generator_truth.csv    per-client-packet ground truth (used only to verify
                                  the dissector, never by the models)

Client packets are byte-exact Artemis protocol messages (see artemis_protocol.py).
Event rates are calibrated so that the per-minute instance rates of the 8 target
events match Table 1 of the paper, while individual sessions vary their objectives
(and hence event mix) as described in Sec. 3.

Usage:  python -m src.generate_dataset
"""
import csv
import json
import struct

import numpy as np

from . import artemis_protocol as ap
from . import config as C

CLIENT_IPS = [f"10.0.0.{11 + i}" for i in range(5)]   # helm, weapons, eng, science, captain
CLIENT_PORTS = [50001 + i for i in range(5)]
SERVER_IP = "10.0.0.2"
HELM, WEAPONS, ENG, SCIENCE, CAPTAIN = range(5)
BASE_EPOCH = 1709287200.0   # 2024-03-01 10:00:00 UTC


# --------------------------------------------------------------------------- #
# Behaviour processes. Each returns a list of (time_s, console, payload_bytes).
# --------------------------------------------------------------------------- #
def poisson_times(rng, rate_per_min, duration_s):
    if rate_per_min <= 0:
        return np.array([])
    n = rng.poisson(rate_per_min * duration_s / 60.0)
    return np.sort(rng.uniform(0, duration_s, n))


def warp_episodes(rng, mult, D):
    """Helm drags the warp slider (burst of Start Warp), cruises, then drops out."""
    out = []
    mean_starts = ap.PAPER_INSTANCE_RATES["Start Warp"] / ap.PAPER_INSTANCE_RATES["Stop Warp"]
    for t in poisson_times(rng, ap.PAPER_INSTANCE_RATES["Stop Warp"] * mult, D):
        n = rng.geometric(1.0 / mean_starts)
        level = int(rng.integers(1, 5))
        for _ in range(n):
            level = int(np.clip(level + rng.choice([-1, 0, 1]), 1, 4))
            out.append((t, HELM, ap.value_int(ap.INT_HELM_SET_WARP, level)))
            t += rng.uniform(0.05, 0.20)
        t += rng.exponential(5.0) + 0.5
        out.append((t, HELM, ap.value_int(ap.INT_HELM_SET_WARP, 0)))
    return out


def steering_manoeuvres(rng, mult, D):
    """Helm turns left/right (several steering packets), then re-centres (0.5)."""
    out = []
    left, right = ap.PAPER_INSTANCE_RATES["Steer Left"], ap.PAPER_INSTANCE_RATES["Steer Right"]
    mean_n = 6.0
    p_right = right / (left + right)
    for t in poisson_times(rng, (left + right) / mean_n * mult, D):
        sign = 1.0 if rng.random() < p_right else -1.0
        dev = rng.uniform(0.02, 0.12)
        for _ in range(rng.geometric(1.0 / mean_n)):
            dev = min(0.5, dev + rng.uniform(0.0, 0.08))
            out.append((t, HELM, ap.value_float(ap.FLT_HELM_SET_STEERING, np.float32(0.5 + sign * dev))))
            t += rng.uniform(0.04, 0.15)
        t += rng.uniform(0.1, 1.0)
        out.append((t, HELM, ap.value_float(ap.FLT_HELM_SET_STEERING, 0.5)))   # centre: no event
    return out


def impulse_changes(rng, mult, D):
    out = []
    slow, fast = ap.PAPER_INSTANCE_RATES["Slow Speed"], ap.PAPER_INSTANCE_RATES["Fast Speed"]
    for t in poisson_times(rng, (slow + fast) * mult, D):
        v = rng.uniform(0.0, 0.5) if rng.random() < slow / (slow + fast) else rng.uniform(0.5, 1.0)
        out.append((t, HELM, ap.value_float(ap.FLT_HELM_SET_IMPULSE, np.float32(v))))
    return out


def torpedo_actions(rng, mult, D):
    """Weapons loads a tube, then (usually) fires it a few seconds later."""
    out = []
    p_fire = ap.PAPER_INSTANCE_RATES["Fire Torpedo"] / ap.PAPER_INSTANCE_RATES["Load Torpedo"]
    for t in poisson_times(rng, ap.PAPER_INSTANCE_RATES["Load Torpedo"] * mult, D):
        tube = int(rng.integers(0, 2))
        ordnance = int(rng.choice(8, p=[0.45, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05]))
        out.append((t, WEAPONS, ap.value_four_ints(ap.FOUR_LOAD_TUBE, tube, ordnance, 0, 0)))
        if rng.random() < p_fire:
            out.append((t + 1.0 + rng.exponential(6.0), WEAPONS, ap.value_int(ap.INT_FIRE_TUBE, tube)))
    return out


def background(rng, D):
    """Non-event client traffic from all consoles."""
    out = []
    # Heartbeats: every console, ~every 3 s.
    for c in range(5):
        t = rng.uniform(0, 3)
        while t < D:
            out.append((t, c, ap.value_int(ap.INT_CLIENT_HEARTBEAT)))
            t += 3.0 + rng.normal(0, 0.1)
    # Engineering energy-slider drags (same family as impulse/steering, different subtype).
    for t in poisson_times(rng, 6.0, D):
        system, v = int(rng.integers(0, 8)), rng.uniform(0.2, 0.5)
        for _ in range(rng.geometric(1 / 6)):
            v = float(np.clip(v + rng.normal(0, 0.05), 0, 1))
            out.append((t, ENG, ap.value_float(ap.FLT_ENG_SET_ENERGY, np.float32(v), system)))
            t += rng.uniform(0.04, 0.12)
    # Engineering coolant drags.
    for t in poisson_times(rng, 3.0, D):
        system, v = int(rng.integers(0, 8)), int(rng.integers(0, 9))
        for _ in range(rng.geometric(1 / 3)):
            v = int(np.clip(v + rng.choice([-1, 1]), 0, 8))
            out.append((t, ENG, ap.value_four_ints(ap.FOUR_ENG_SET_COOLANT, system, v, 0, 0)))
            t += rng.uniform(0.1, 0.4)
    # Helm pitch manoeuvres (valueFloat, range [-1, 1]), ending level.
    for t in poisson_times(rng, 3.0, D):
        sign, v = rng.choice([-1.0, 1.0]), 0.0
        for _ in range(rng.geometric(1 / 4)):
            v = min(1.0, v + rng.uniform(0.05, 0.3))
            out.append((t, HELM, ap.value_float(ap.FLT_HELM_SET_PITCH, np.float32(sign * v))))
            t += rng.uniform(0.04, 0.15)
        out.append((t + rng.uniform(0.2, 1.0), HELM, ap.value_float(ap.FLT_HELM_SET_PITCH, 0.0)))
    simple = [
        # (rate/min, console, builder)
        (2.0, ENG, lambda: ap.value_four_ints(ap.FOUR_ENG_SEND_DAMCON, int(rng.integers(0, 3)),
                                              int(rng.integers(0, 5)), int(rng.integers(0, 5)), int(rng.integers(0, 10)))),
        (0.2, WEAPONS, lambda: ap.value_four_float_first(ap.FOUR_CONVERT_TORPEDO, float(rng.integers(0, 2)))),
        (6.0, WEAPONS, lambda: ap.value_int(ap.INT_SET_WEAPONS_TARGET, int(rng.integers(1000, 4000)))),
        (0.2, WEAPONS, lambda: ap.value_int(ap.INT_UNLOAD_TUBE, int(rng.integers(0, 2)))),
        (0.5, WEAPONS, lambda: ap.value_int(ap.INT_SET_BEAM_FREQ, int(rng.integers(0, 5)))),
        (0.3, WEAPONS, lambda: ap.value_int(ap.INT_TOGGLE_AUTO_BEAMS, 0)),
        (0.8, WEAPONS, lambda: ap.value_int(ap.INT_TOGGLE_SHIELDS, 0)),
        (8.0, SCIENCE, lambda: ap.value_int(ap.INT_SCI_SELECT, int(rng.integers(1000, 4000)))),
        (3.0, SCIENCE, lambda: ap.value_int(ap.INT_SCI_SCAN, int(rng.integers(1000, 4000)))),
        (5.0, CAPTAIN, lambda: ap.value_int(ap.INT_CAPTAIN_SELECT, int(rng.integers(1000, 4000)))),
        (3.0, CAPTAIN, lambda: ap.value_int(ap.INT_SET_MAIN_SCREEN, int(rng.integers(0, 7)))),
        (0.2, CAPTAIN, lambda: ap.value_int(ap.INT_TOGGLE_RED_ALERT, 0)),
        (0.2, HELM, lambda: ap.value_int(ap.INT_HELM_REQUEST_DOCK, 0)),
        (0.3, HELM, lambda: ap.value_int(ap.INT_HELM_TOGGLE_REVERSE, 0)),
        (1.0, HELM, lambda: ap.value_int(ap.INT_CLIMB_DIVE, int(rng.choice([-1, 1])))),
        (1.0, CAPTAIN, lambda: ap.value_int(ap.INT_BUTTON_CLICK, 0x0D, int(rng.integers(-2**31, 2**31)))),
    ]
    for rate, console, build in simple:
        for t in poisson_times(rng, rate, D):
            out.append((t, console, build()))
    # Keystrokes (Windows virtual-key codes) from random consoles.
    keys = [0x20, 0x25, 0x26, 0x27, 0x28] + list(range(0x30, 0x3A)) + list(range(0x41, 0x5B))
    for t in poisson_times(rng, 15.0, D):
        out.append((t, int(rng.integers(0, 5)), ap.value_int(ap.INT_KEYSTROKE, int(rng.choice(keys)))))
    return out


def server_traffic(rng, D):
    """Server-to-client packets (removed by the destination-port filter)."""
    out = []
    for c in range(5):
        t = rng.uniform(0, 1)
        while t < D:
            out.append((t, c, ap.server_packet(ap.T_SERVER_HEARTBEAT)))
            t += 1.0 + rng.normal(0, 0.02)
        for t in poisson_times(rng, 30.0, D):
            body = rng.integers(0, 256, int(rng.integers(40, 300)), dtype=np.uint8).tobytes()
            out.append((t, c, ap.server_packet(ap.T_OBJECT_BIT_STREAM, body)))
    return out


# --------------------------------------------------------------------------- #
# Minimal pcap writer (Ethernet / IPv4 / TCP), with valid checksums.
# --------------------------------------------------------------------------- #
def _checksum(data):
    if len(data) % 2:
        data += b"\x00"
    s = sum(struct.unpack(f"!{len(data) // 2}H", data))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return ~s & 0xFFFF


def _ip(addr):
    return bytes(int(x) for x in addr.split("."))


class PcapWriter:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        self.seq = {}
        self.ip_id = 0

    def write(self, ts, src, sport, dst, dport, payload):
        key = (src, sport, dst, dport)
        seq = self.seq.get(key, 1000)
        self.seq[key] = (seq + len(payload)) & 0xFFFFFFFF
        tcp = struct.pack("!HHIIBBHHH", sport, dport, seq, 1, 5 << 4, 0x18, 64240, 0, 0)
        pseudo = _ip(src) + _ip(dst) + struct.pack("!BBH", 0, 6, len(tcp) + len(payload))
        csum = _checksum(pseudo + tcp + payload)
        tcp = tcp[:16] + struct.pack("!H", csum) + tcp[18:]
        self.ip_id = (self.ip_id + 1) & 0xFFFF
        ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(tcp) + len(payload), self.ip_id,
                         0x4000, 64, 6, 0, _ip(src), _ip(dst))
        ip = ip[:10] + struct.pack("!H", _checksum(ip)) + ip[12:]
        eth = b"\x02\x00\x00\x00\x00\x02" + b"\x02\x00\x00\x00\x00\x01" + b"\x08\x00"
        frame = eth + ip + tcp + payload
        sec = int(ts)
        usec = int(round((ts - sec) * 1e6))
        self.f.write(struct.pack("<IIII", sec, usec, len(frame), len(frame)) + frame)

    def close(self):
        self.f.close()


# --------------------------------------------------------------------------- #
def _normalised_multipliers(sessions, key):
    total = sum(s["minutes"] for s in sessions)
    mean = sum(s[key] * s["minutes"] for s in sessions) / total
    return [s[key] / mean for s in sessions]


def truth_label(payload):
    ptype, subtype = struct.unpack_from("<II", payload, 20)
    if ptype == ap.T_VALUE_FLOAT:
        value = struct.unpack_from("<f", payload, 28)[0]
    elif len(payload) >= 32:
        value = struct.unpack_from("<i", payload, 28)[0]
    else:
        value = 0
    return ap.event_from_fields(ptype, subtype, value)


def main():
    rng = np.random.default_rng(C.SEED)
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    mults = {k: _normalised_multipliers(C.SESSIONS, k) for k in ("warp", "steer", "impulse", "torpedo")}

    client, server, sessions_meta = [], [], []
    offset = 0.0
    for i, s in enumerate(C.SESSIONS):
        D = s["minutes"] * 60.0
        pk = []
        pk += warp_episodes(rng, mults["warp"][i], D)
        pk += steering_manoeuvres(rng, mults["steer"][i], D)
        pk += impulse_changes(rng, mults["impulse"][i], D)
        pk += torpedo_actions(rng, mults["torpedo"][i], D)
        pk += background(rng, D)
        pk = [(t + offset, c, b) for t, c, b in pk if 0 <= t < D]
        client += pk
        server += [(t + offset, c, b) for t, c, b in server_traffic(rng, D)]
        sessions_meta.append({"name": s["name"], "start_s": offset, "end_s": offset + D})
        offset += D

    # Order chronologically and make client timestamps strictly increasing (1 us resolution)
    client.sort(key=lambda x: x[0])
    times = np.round(np.array([p[0] for p in client]), 6)
    for k in range(1, len(times)):
        if times[k] <= times[k - 1]:
            times[k] = times[k - 1] + 1e-6
    client = [(float(times[k]), c, b) for k, (_, c, b) in enumerate(client)]

    frames = [(t, "c", c, b) for t, c, b in client] + [(t, "s", c, b) for t, c, b in server]
    frames.sort(key=lambda x: x[0])
    w = PcapWriter(C.PCAP_PATH)
    for t, direction, c, b in frames:
        if direction == "c":
            w.write(BASE_EPOCH + t, CLIENT_IPS[c], CLIENT_PORTS[c], SERVER_IP, ap.ARTEMIS_PORT, b)
        else:
            w.write(BASE_EPOCH + t, SERVER_IP, ap.ARTEMIS_PORT, CLIENT_IPS[c], CLIENT_PORTS[c], b)
    w.close()

    labels = [truth_label(b) for _, _, b in client]
    with open(C.RAW_DIR / "generator_truth.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["time_s", "event"])
        wr.writerows((f"{t:.6f}", lab) for (t, _, _), lab in zip(client, labels))

    minutes = offset / 60.0
    counts = {e: labels.count(e) for e in ap.EVENTS}
    meta = {
        "base_epoch": BASE_EPOCH,
        "duration_min": minutes,
        "sessions": sessions_meta,
        "n_client_packets": len(client),
        "n_server_packets": len(server),
        "event_counts": counts,
        "instance_rate_per_min": {e: counts[e] / minutes for e in ap.EVENT_NAMES},
        "paper_instance_rate_per_min": ap.PAPER_INSTANCE_RATES,
    }
    with open(C.SESSIONS_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {C.PCAP_PATH} ({len(frames)} frames, {len(client)} client packets, {minutes:.1f} min)")
    for e in ap.EVENT_NAMES:
        print(f"  {e:13s} {counts[e]:6d}  {counts[e] / minutes:6.1f}/min  (paper {ap.PAPER_INSTANCE_RATES[e]}/min)")
    print(f"  {'No Event':13s} {counts['No Event']:6d}")


if __name__ == "__main__":
    main()
