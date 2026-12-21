# LARA · Lag-Aware Label Re-Alignment

A human observer records an event 450 ms late. Several packets have arrived in the meantime. Which packet should the classifier learn from?

LARA treats that packet's identity as a latent variable. It alternates between matching delayed log entries to packets and learning which payloads and delays make those matches plausible.

**Muhammad Umer and Maaz Bilal** · FAST NUCES Islamabad  
[Research manuscript](paper/main.pdf) · [Results by scenario](results/phase2_summary.md) · [Alignment code](src/realign.py) · [Tests](tests/test_lara.py)

## Results on synthetic traffic

All experiments use **one synthetic Artemis capture** with 50,011 client packets across five simulated sessions. The payload format strongly identifies events. These scores measure recovery from simulated annotation errors. They do not establish performance on real traffic or human logs.

Mean test macro-F1 (%) across three contiguous folds and three noise seeds, using XGBoost and nine packet classes including no event.

| Simulated observer | Preceding packet | Subtract 450 ms | Subtract true mean | LARA |
|---|---:|---:|---:|---:|
| Narrow Gaussian | 22.7 | 97.0 | 96.9 | **100.0** |
| Right-skewed delay | 17.5 | 50.3 | 41.6 | **99.9** |
| Slow observer | 14.4 | 18.6 | 90.5 | **100.0** |
| Right-skewed delay with label errors | 13.7 | 34.9 | 28.6 | **99.0** |

![Packet macro-F1 by delay scenario with sample standard deviations](figures/p2_main.png)

The oracle knows the mean simulated lag, but individual delays vary. Training sets overlap and repeated seeds reuse test packets. Error bars describe run-to-run variation. The [original records](results/phase2_main.csv) include confusion matrices and alignment diagnostics.

## How alignment works

1. **Find candidates.** Binary search retrieves packets in the two seconds preceding each log entry. The initial fit spreads one unit of event weight across each candidate set.
2. **Score unseen packets.** Train on contiguous blocks and predict on held-out blocks. Divide each class probability by its estimated frequency to give rare events a chance to compete.
3. **Assign labels.** Combine log probability lift with log delay density. Greedily take one-to-one matches, then reject assigned matches with insufficient lift.
4. **Refit.** Estimate a smoothed lag histogram from sufficiently unambiguous matches and refit the classifier. After four hard-EM iterations, train the final classifier on the aligned labels.

![True and learned delay distributions across five simulated observers](figures/p2_lag.png)

Greedy matching can miss a better global assignment. A wide search interval can put a frequent event in nearly every candidate set, weakening the initial training signal. See the [ablation results](results/tbl_p2_ablation.csv), especially the four-second interval. The original no_lift prototype also changed its rejection threshold, so that comparison cannot isolate the effect of normalization.

## Supplementary experiments

The [32 additional runs](results/validation.csv) use a smaller XGBoost model throughout (16 trees, depth 4, seed 0 for the simulated observer). Compare methods within each experiment. The original grid used different model settings.

**Leave one session out.** For right-skewed delays, each of the five simulated sessions served as the test set once. Averaging the five session scores equally gave 14.87% for the preceding packet, 40.14% for the fixed shift, 30.45% for the oracle shift and **99.92% for LARA**. These sessions share a generator and protocol.

**Controlled ablations.** With right-skewed delays and label errors, each variant used the same three contiguous folds and simulated logs. Each row changes one setting from the full configuration.

| Variant | Training-label macro-F1 | Test macro-F1 |
|---|---:|---:|
| Full | 93.49% | 99.80% |
| Uniform lag prior | 93.46% | 99.76% |
| One iteration | 90.39% | 92.10% |
| No abstention | 76.45% | 99.57% |

Rejecting low-lift matches made the recovered labels substantially cleaner, but the downstream classifier was already robust to many of those errors. Learning the lag density made little difference to test performance here.

Run `python -m src.validation` to resume the [supplementary experiment](src/validation.py). For a fresh run, move the validation CSV aside first. These runs used Python 3.12, NumPy 2.5.5, scikit-learn 1.10.0 and XGBoost 3.4.1.

## Run locally

Use Python 3.12 from the repository root. The synthetic packets and event log are included.

~~~bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell instead
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt pytest
python -m pytest -q
python -m src.audit
~~~

Run one fresh comparison and save it separately from the archived experiments.

~~~bash
python -m src.run_phase2 --scenarios L3_exgauss --methods naive lara --folds 0 --seeds 0 --out smoke.csv
~~~

The runners resume from CSV keys. To retrain the original grids, use a separate checkout, move its results directory aside, then run [run_phase2.sh](run_phase2.sh) or [run_phase2.ps1](run_phase2.ps1). With the supplied records these scripts skip completed fits and regenerate tables and figures. Library versions and hardware may affect results. The earlier deep learning baselines additionally require [PyTorch](requirements-full.txt).

## Verification and provenance

The [audit](src/audit.py) checks experiment keys, true class counts and per-class and macro-F1 against saved confusion matrices. It recomputes 575 packet scores (543 archived and 32 supplementary) without retraining. The 42 [window baselines](results/window_baseline.csv) only store aggregate scores and sample counts, so the audit checks grid coverage and score ranges for those records.

The manuscript is a student research project. It builds on the event detection task described by [Rodda et al. (2024)](https://doi.org/10.1016/j.procs.2024.09.635). The original capture was unavailable. The [generator](src/generate_dataset.py), [protocol implementation](src/artemis_protocol.py) and [noise scenarios](src/scenarios.py) document the simulation.
