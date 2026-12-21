"""Central configuration: paths, seeds and experiment settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

PCAP_PATH = RAW_DIR / "artemis_capture.pcap"
SESSIONS_PATH = RAW_DIR / "sessions.json"
EVENT_LOG_PATH = RAW_DIR / "event_log.csv"
PACKETS_PATH = PROCESSED_DIR / "packets.npz"

SEED = 42

# ---- Dataset (Sec. 3 of the paper) ----
# Five simulations with different high-level objectives, ~131 min in total.
SESSIONS = [
    # name, minutes, rate multipliers per behaviour group
    {"name": "patrol", "minutes": 24, "warp": 1.30, "steer": 1.00, "impulse": 0.80, "torpedo": 0.50},
    {"name": "combat", "minutes": 26, "warp": 0.60, "steer": 1.30, "impulse": 1.40, "torpedo": 2.20},
    {"name": "exploration", "minutes": 30, "warp": 1.40, "steer": 0.80, "impulse": 0.70, "torpedo": 0.30},
    {"name": "escort", "minutes": 25, "warp": 0.90, "steer": 1.10, "impulse": 1.20, "torpedo": 1.00},
    {"name": "siege", "minutes": 26, "warp": 0.80, "steer": 0.90, "impulse": 0.90, "torpedo": 1.40},
]

# ---- Simulated annotation errors (Sec. 3 of the paper) ----
P_FALSE_NEGATIVE = 0.05
P_CONFUSION = 0.05
P_FALSE_POSITIVE = 0.02
LAG_MEAN_S = 0.450
LAG_STD_S = 0.030

# ---- Evaluation protocol ----
N_FOLDS = 3                     # contiguous (unshuffled) folds; train on 2, test on 1

# Per-window experiments
CLASSICAL_WINDOW_SIZES = [5, 15, 45]
DL_WINDOW_SIZES = [5, 10, 20]
# Compute caps for the CPU-only environment (see README / report).
MAX_TRAIN_WINDOWS_CLASSICAL = 5000
MAX_TEST_WINDOWS_CLASSICAL = 3000
MAX_TRAIN_WINDOWS_DL = 10000

# Deep-learning training
DL_EPOCHS = 8
DL_BATCH = 256
DL_LR = 1e-3
DL_L1 = 1e-5
DL_VAL_FRACTION = 0.1
DL_PATIENCE = 2
