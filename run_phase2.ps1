# Reproduce every Phase 2 result (Windows PowerShell). Run from the project root:
#   powershell -ExecutionPolicy Bypass -File run_phase2.ps1
# The dataset is rebuilt exactly as in Phase 1 only if data/processed/packets.npz is missing.
$ErrorActionPreference = "Stop"
function Run([string[]]$cmd) {
    Write-Host ">> python $($cmd -join ' ')"
    & python @cmd
    if ($LASTEXITCODE -ne 0) { throw "Command failed: python $($cmd -join ' ')" }
}
if (-not (Test-Path "data/processed/packets.npz")) {
    Run @("-m", "src.generate_dataset")
    Run @("-m", "src.dissector")
    Run @("-m", "src.preprocess")
}
Run @("-m", "src.run_phase2")                     # main grid: 8 scenarios x 4 methods, XGB, 3 folds x 3 seeds
Run @("-m", "src.run_window_baseline")            # base-paper window remedy, W = 15, 45
Run @("-m", "src.run_phase2", "--models", "DT", "RF", "SVM", "KNN", "--seeds", "0",
      "--scenarios", "L1_paper", "L3_exgauss", "L5_multi", "N+L1_paper", "--out", "phase2_models.csv")
Run @("-m", "src.run_phase2", "--ablation", "--scenarios", "L3_exgauss", "L5_multi", "N+L1_paper")
Run @("-m", "src.make_phase2_figures")            # figures/p2_*, results/tbl_p2_*.csv, results/phase2_summary.md
Run @("-m", "src.make_tables_tex")                # paper/tables/*.tex
