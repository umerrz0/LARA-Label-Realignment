"""LARA: Lag-Aware Re-Alignment of event labels (Phase 2 contribution).

Problem
-------
A human observer logs event e_j at time tau_j, but tau_j lags the packet that actually
carried the event by an unknown reaction delay d_j >= 0. The base paper (Rodda et al.,
Sec. 4.1.2) joins each logged event to the most recent packet before tau_j, which puts the
label several packets after the true one. Its fix is to classify whole windows instead,
which gives up per-packet resolution and still loses accuracy.

Idea
----
Treat each log entry as a *bag* of candidate packets, the packets whose arrival time
t_i lies in [tau_j - d_max, tau_j - d_min]. Exactly one of them (if the entry is correct)
carries event e_j. This is a multiple-instance / latent-alignment problem, which we solve
with a hard-EM loop:

  init  : soft labels, every candidate gets class e_j with weight 1/|C_j|
  E-step: score every candidate with  log p_f(e_j | x_i) + log pi(tau_j - t_i)
          and assign each entry to one packet (greedy, one entry per packet,
          one packet per entry). Posteriors are divided by the class prior
          (a "lift"), so rare events are not drowned out by frequent ones.
          Entries whose assigned candidate has lift < min_lift are dropped (they are
          likely false positives or confusions from the observer).
  M-step: refit the classifier f on the hard labels, and re-estimate the lag
          density pi non-parametrically from the residuals tau_j - t_{a_j}.

p_f is always computed *out-of-fold* (cross-fitting over contiguous blocks of the
training data), otherwise a flexible model would just reproduce its own labels.

Only an upper bound d_max on the reaction delay is needed; the lag distribution itself
is learned and reported.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from sklearn.preprocessing import LabelEncoder

N_CLASSES = 9  # 0 = no event, 1..8 = events

# Ablation switch (see run_phase2.ABLATIONS): None | "no_lift" | "no_crossfit"
_VARIANT = None


@contextmanager
def variant(name):
    global _VARIANT
    old, _VARIANT = _VARIANT, name
    try:
        yield
    finally:
        _VARIANT = old


@dataclass
class LaraConfig:
    d_min: float = 0.0          # s, lower bound of reaction delay
    d_max: float = 2.0          # s, upper bound of reaction delay (only prior knowledge used)
    n_iter: int = 4             # hard-EM iterations after the soft initialisation
    n_cross: int = 2            # contiguous cross-fitting blocks for out-of-fold posteriors
    min_lift: float = 2.0       # abstain if p(e_j | x_{a_j}) / prior(e_j) < min_lift
    ambig_ratio: float = 0.5    # entry is "unambiguous" if 2nd-best lift < ratio * best lift
    learn_lag: bool = True      # re-estimate pi from residuals (else keep uniform prior)
    bin_s: float = 0.025        # histogram bin width of the non-parametric lag model
    smooth_bins: int = 2        # Gaussian smoothing (in bins) of the lag histogram
    eps_uniform: float = 0.02   # mixture weight of the uniform floor in pi


@dataclass
class LaraResult:
    labels: np.ndarray                   # realigned per-packet training labels
    history: list = field(default_factory=list)   # per-iteration diagnostics
    lag_edges: np.ndarray = None
    lag_density: np.ndarray = None


# --------------------------------------------------------------------------- #
def candidate_pairs(times, tau, d_min, d_max):
    """All (entry j, packet i) with tau_j - d_max <= t_i <= tau_j - d_min."""
    lo = np.searchsorted(times, tau - d_max, side="left")
    hi = np.searchsorted(times, tau - d_min, side="right")
    sizes = np.maximum(hi - lo, 0)
    j = np.repeat(np.arange(len(tau)), sizes)
    offs = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    i = np.repeat(lo, sizes) + offs
    return j, i, sizes


def _fit(model_fn, X, y, w=None):
    le = LabelEncoder().fit(y)
    if len(le.classes_) == 1:
        from sklearn.dummy import DummyClassifier
        m = DummyClassifier(strategy="prior")
    else:
        m = model_fn()
    if w is None:
        m.fit(X, le.transform(y))
    else:
        m.fit(X, le.transform(y), sample_weight=w)
    return m, le


def _proba_full(m, le, X):
    """Predicted probabilities for all 9 classes (zeros for classes unseen in training)."""
    P = np.zeros((len(X), N_CLASSES))
    P[:, le.classes_] = m.predict_proba(X)
    return P


def _soft_rows(n, pj, pi, ev, w_pair):
    """Duplicate rows: (packet, event, weight) per pair + a 'no event' row per packet."""
    w_event = np.bincount(pi, weights=w_pair, minlength=n)
    w_none = np.clip(1.0 - w_event, 0.0, None)
    keep = w_none > 1e-6
    rows = np.concatenate([pi, np.arange(n)[keep]])
    ys = np.concatenate([ev[pj], np.zeros(keep.sum(), dtype=np.int64)])
    ws = np.concatenate([w_pair, w_none[keep]])
    return rows, ys, ws


def _cross_fit_proba(model_fn, X, n, n_cross, rows, ys, ws=None):
    """Out-of-fold class posteriors for every packet, contiguous blocks."""
    P = np.zeros((n, N_CLASSES))
    if _VARIANT == "no_crossfit":            # in-sample posteriors (ablation)
        m, le = _fit(model_fn, X[rows], ys, ws)
        return _proba_full(m, le, X)
    bounds = np.linspace(0, n, n_cross + 1).astype(int)
    for k in range(n_cross):
        a, b = bounds[k], bounds[k + 1]
        tr = (rows < a) | (rows >= b)
        m, le = _fit(model_fn, X[rows[tr]], ys[tr], None if ws is None else ws[tr])
        P[a:b] = _proba_full(m, le, X[a:b])
    return P


def _lag_edges(cfg):
    bins = int(np.ceil((cfg.d_max - cfg.d_min) / cfg.bin_s))
    return np.linspace(cfg.d_min, cfg.d_max, bins + 1)


def _lag_density(resid, cfg):
    edges = _lag_edges(cfg)
    h, _ = np.histogram(resid, bins=edges)
    h = h.astype(float)
    if cfg.smooth_bins > 0:
        radius = int(np.ceil(4 * cfg.smooth_bins))
        k = np.arange(-radius, radius + 1)
        g = np.exp(-0.5 * (k / cfg.smooth_bins) ** 2)
        h = np.convolve(h, g / g.sum(), mode="full")[radius:radius + len(h)]
    p = h / h.sum() if h.sum() else np.full(len(h), 1 / len(h))
    p = (1 - cfg.eps_uniform) * p + cfg.eps_uniform / len(p)
    return edges, p / np.diff(edges)  # density per second


def _lag_logpdf(r, edges, dens):
    b = np.clip(np.searchsorted(edges, r, side="right") - 1, 0, len(dens) - 1)
    return np.log(dens[b])


def _assign(score, pj, pi, n_entries):
    """Greedy one-to-one assignment: highest-scoring pairs first."""
    order = np.argsort(-score, kind="stable")
    entry_done = np.zeros(n_entries, dtype=bool)
    packet_used = {}
    a = np.full(n_entries, -1, dtype=np.int64)
    for k in order:
        j, i = pj[k], pi[k]
        if entry_done[j] or i in packet_used:
            continue
        a[j] = i
        entry_done[j] = True
        packet_used[i] = True
    return a


def _unambiguous(loglift, pj, m, log_ratio):
    """True for entries whose best candidate beats the runner-up by 1/ratio in lift."""
    if not len(pj):
        return np.zeros(m, dtype=bool)
    order = np.lexsort((-loglift, pj))
    pj_s, ll_s = pj[order], loglift[order]
    first = np.r_[True, pj_s[1:] != pj_s[:-1]]
    b1 = np.full(m, -np.inf); b2 = np.full(m, -np.inf)
    b1[pj_s[first]] = ll_s[first]
    second = np.r_[False, first[:-1]] & ~first
    b2[pj_s[second]] = ll_s[second]
    return b2 < b1 + log_ratio


# --------------------------------------------------------------------------- #
def lara(times, X, tau, ev, model_fn, cfg=None, true_labels=None, verbose=False):
    """Realign a lagged (and possibly noisy) event log to packets.

    times : (n,) sorted packet arrival times of the training data
    X     : (n, F) packet features
    tau   : (m,) logged event times;  ev : (m,) logged event ids (1..8)
    model_fn : zero-arg factory of a classifier with fit(sample_weight)/predict_proba
    true_labels : optional (n,) ground truth, only used for diagnostics
    """
    cfg = cfg or LaraConfig()
    times, X, tau, ev = map(np.asarray, (times, X, tau, ev))
    n, m = len(times), len(tau)
    if times.ndim != 1 or X.ndim != 2 or len(X) != n or tau.shape != (m,) or ev.shape != (m,):
        raise ValueError("Expected aligned packet and log arrays")
    if not np.isfinite(times).all() or not np.isfinite(tau).all() or np.any(times[1:] < times[:-1]):
        raise ValueError("Timestamps must be finite and packets sorted")
    if m and (ev.dtype.kind not in "iu" or np.any((ev < 1) | (ev >= N_CLASSES))):
        raise ValueError("Event IDs must be integers in 1..8")
    ev = ev.astype(np.int64)
    if not (2 <= cfg.n_cross <= n and cfg.n_iter >= 1 and np.isfinite([cfg.d_min, cfg.d_max, cfg.bin_s]).all()
            and cfg.d_min < cfg.d_max
            and cfg.bin_s > 0 and 0 < cfg.ambig_ratio <= 1 and 0 < cfg.eps_uniform <= 1
            and cfg.smooth_bins >= 0 and cfg.min_lift >= 0):
        raise ValueError("Invalid LARA configuration or insufficient packets")
    pj, pi, sizes = candidate_pairs(times, tau, cfg.d_min, cfg.d_max)
    hist = []

    # ---- initialisation: uniform soft labels over each bag ----
    w_pair = 1.0 / sizes[pj]
    rows, ys, ws = _soft_rows(n, pj, pi, ev, w_pair)
    P = _cross_fit_proba(model_fn, X, n, cfg.n_cross, rows, ys, ws)
    edges = _lag_edges(cfg)
    dens = np.full(len(edges) - 1, 1.0 / (cfg.d_max - cfg.d_min))

    prior = np.bincount(ev, minlength=N_CLASSES) / n
    log_prior = np.log(np.maximum(prior, 1e-12))
    log_thr = np.log(cfg.min_lift) if cfg.min_lift > 0 else -np.inf
    if _VARIANT == "no_lift":                # raw posteriors, fixed threshold 0.2 (ablation)
        log_prior = np.zeros(N_CLASSES)
        log_thr = np.log(0.2)
    labels = np.zeros(n, dtype=np.int64)
    for it in range(cfg.n_iter):
        # ---- E-step ----
        loglift = np.log(P[pi, ev[pj]] + 1e-9) - log_prior[ev[pj]]
        resid = tau[pj] - times[pi]
        score = loglift + _lag_logpdf(resid, edges, dens)
        a = _assign(score, pj, pi, m)
        ok = a >= 0
        best = np.full(m, -np.inf)
        best[ok] = np.log(P[a[ok], ev[ok]] + 1e-9) - log_prior[ev[ok]]
        keep = ok & (best >= log_thr)
        labels = np.zeros(n, dtype=np.int64)
        labels[a[keep]] = ev[keep]
        # ambiguity: second-best candidate lift within the bag (ignoring the lag prior)
        unamb = keep & _unambiguous(loglift, pj, m, np.log(cfg.ambig_ratio))
        r_keep = tau[unamb] - times[a[unamb]]
        if cfg.learn_lag and unamb.sum() > 30:
            edges, dens = _lag_density(r_keep, cfg)
        d = {"iter": it, "kept": int(keep.sum()), "unambiguous": int(unamb.sum()), "entries": int(m),
             "lag_median": float(np.median(r_keep)) if len(r_keep) else np.nan,
             "lag_mean": float(np.mean(r_keep)) if len(r_keep) else np.nan,
             "lag_std": float(np.std(r_keep)) if len(r_keep) else np.nan}
        if true_labels is not None:
            d.update(label_quality(true_labels, labels))
        hist.append(d)
        if verbose:
            print("   LARA", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)
        # ---- M-step (out-of-fold posteriors for the next E-step) ----
        if it < cfg.n_iter - 1:
            P = _cross_fit_proba(model_fn, X, n, cfg.n_cross, np.arange(n), labels)
    return LaraResult(labels=labels, history=hist, lag_edges=edges, lag_density=dens)


def label_quality(y_true, y_lab):
    """How well training labels match the truth (event packets only)."""
    from sklearn.metrics import f1_score
    ev_true = y_true > 0
    hit = (y_lab == y_true) & ev_true
    return {"label_recall": float(hit.sum() / max(ev_true.sum(), 1)),
            "label_precision": float(((y_lab == y_true) & (y_lab > 0)).sum() / max((y_lab > 0).sum(), 1)),
            "label_f1": float(f1_score(y_true, y_lab, labels=list(range(N_CLASSES)), average="macro",
                                       zero_division=0))}
