#!/usr/bin/env bash
# Reproduce every Phase 2 result (Linux/macOS). Run from the project root.
# Steps 1-3 rebuild the dataset exactly as in Phase 1 (skip them if data/processed/packets.npz exists).
set -e
if [ ! -f data/processed/packets.npz ]; then
  python -m src.generate_dataset
  python -m src.dissector
  python -m src.preprocess
fi
python -m src.run_phase2                                   # main grid: 8 scenarios x 4 methods, XGB, 3 folds x 3 seeds
python -m src.run_window_baseline                          # base-paper window remedy, W = 15, 45
python -m src.run_phase2 --models DT RF SVM KNN --seeds 0 \
       --scenarios L1_paper L3_exgauss L5_multi N+L1_paper --out phase2_models.csv   # other classifiers
python -m src.run_phase2 --ablation --scenarios L3_exgauss L5_multi N+L1_paper      # LARA ablations
python -m src.make_phase2_figures                          # figures + summary tables
python -m src.make_tables_tex                              # LaTeX tables in paper/tables/
