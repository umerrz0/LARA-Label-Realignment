"""Annotation-error scenarios for Phase 2 (applied to the TRAINING event log only).

The base paper simulates one reaction-time model, dt ~ N(450 ms, (30 ms)^2). Human reaction
times are known to be right-skewed and far more variable than that, and the observer is
unknown in practice, so we stress-test with a family of lag models:

  L1 paper      N(450, 30^2) ms                         (base paper, Sec. 3)
  L2 highvar    N(450, 150^2) ms, truncated at 50 ms    (5x the spread)
  L3 exgauss    N(350, 50^2) + Exp(mean 250) ms         (ex-Gaussian, classic RT shape; mean 600)
  L4 slow       N(900, 60^2) ms                         (a slower observer; mean unknown to baselines)
  L5 multi      one observer per session, means 300/450/600/750/900 ms, sd 60 ms
  N+L1, N+L3    mislabelling (FN 5 %, confusion 5 %, FP 2 %) followed by L1 / L3 lag
"""
import json

import numpy as np

from . import config as C
from . import data as D

SCENARIOS = ["perfect", "L1_paper", "L2_highvar", "L3_exgauss", "L4_slow", "L5_multi",
             "N+L1_paper", "N+L3_exgauss"]
LAGGED = [s for s in SCENARIOS if s != "perfect"]
PRETTY = {"perfect": "Perfect", "L1_paper": "L1 Paper", "L2_highvar": "L2 High-var",
          "L3_exgauss": "L3 Ex-Gauss", "L4_slow": "L4 Slow", "L5_multi": "L5 Multi-obs",
          "N+L1_paper": "N+L1", "N+L3_exgauss": "N+L3"}
SESSION_MEANS = [0.30, 0.45, 0.60, 0.75, 0.90]


def _session_index(t):
    s = json.load(open(C.SESSIONS_PATH))
    rel = t - s["base_epoch"]
    starts = np.array([x["start_s"] for x in s["sessions"]])
    return np.clip(np.searchsorted(starts, rel, side="right") - 1, 0, len(starts) - 1)


def sample_lag(kind, t, rng):
    n = len(t)
    if kind == "paper":
        return rng.normal(0.450, 0.030, n)
    if kind == "highvar":
        return np.maximum(rng.normal(0.450, 0.150, n), 0.050)
    if kind == "exgauss":
        return rng.normal(0.350, 0.050, n) + rng.exponential(0.250, n)
    if kind == "slow":
        return rng.normal(0.900, 0.060, n)
    if kind == "multi":
        mu = np.array(SESSION_MEANS)[_session_index(t)]
        return rng.normal(mu, 0.060)
    raise ValueError(kind)


def training_log(scenario, times, y_true, rng):
    """(tau, ev, lag) of the observer log for one contiguous training segment.

    `lag` is the true simulated delay per entry, including false positives.
    It is used for diagnostics and by the oracle baseline.
    """
    labels = y_true
    if scenario.startswith("N+"):
        labels = D.simulate_mislabeling(y_true, rng)
    t, e = D.log_from_packet_labels(times, labels)
    if scenario == "perfect":
        return t, e, np.zeros(len(t))
    kind = scenario.split("_")[-1]
    lag = sample_lag(kind, t, rng)
    return t + lag, e, lag


def assumed_lag_mean():
    """What a practitioner following the base paper would assume (Sec. 3)."""
    return 0.450
