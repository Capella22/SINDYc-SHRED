"""
Re-score the reconstruction-only baselines in physical units, against the unsmoothed full state and on the test window, which is the convention used for the proposed model.
The saved per-case predictions are reused, so nothing is retrained.

pred is generated from the case_in lag windows and is therefore aligned to target time index i + lags - 1, so the ground truth has to be sliced as x_full_scaled[lags-1 : lags-1 + n_usable] before the test window is taken.
"""
from __future__ import annotations

import sys
import csv
from pathlib import Path
from typing import List, Dict

import numpy as np

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
for p in (str(_HERE), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
import baseline_common as bc


# CONFIG
METHODS = ["senseiver", "fno", "deeponet"]
SEEDS = list(bc.DEFAULT_SEEDS)
CASES = list(bc.BASELINE_CFG["case_ids"])

RESULTS_DIR = bc.RESULTS_ROOT


def _find_results_dir() -> Path:
    if not any((RESULTS_DIR / f"recon_{m}").exists() for m in METHODS):
        raise FileNotFoundError(f"No recon_* folders found under {RESULTS_DIR}")
    return RESULTS_DIR


# Reconstruction metric in physical units on the aligned test window.
def _recon_phys_for_case(data: bc.PreparedData, case_id: str,
                         pred_scaled: np.ndarray) -> Dict:
    pc = data.case(case_id)
    lags = data.cfg.lags
    n_usable = len(pc["ctrl_aligned"])
    n_train = int(pc["n_train"]); n_valid = int(pc["n_valid"])
    test_start = n_train + n_valid

    # Unsmoothed full state, aligned with the same lags-1 offset as pred.
    gt_scaled = pc["x_full_scaled"][lags - 1: lags - 1 + n_usable]
    gt_phys = data.scaler.inverse_transform(np.asarray(gt_scaled))
    pred_phys = data.scaler.inverse_transform(np.asarray(pred_scaled)[:n_usable])

    T = min(len(gt_phys), len(pred_phys))
    gt_phys, pred_phys = gt_phys[:T], pred_phys[:T]

    gt_t = gt_phys[test_start:]
    pr_t = pred_phys[test_start:]
    err = pr_t - gt_t

    recon_rmse = float(np.sqrt(np.mean(err ** 2)))                  # physical units
    std_per = np.clip(np.std(gt_t, axis=0), 1e-12, None)
    nrmse_per = np.sqrt(np.mean(err ** 2, axis=0)) / std_per         # per bus
    return {
        "recon_rmse_phys": recon_rmse,
        "recon_nrmse_phys": float(np.mean(nrmse_per)),
        "n_test": int(len(gt_t)),
    }


def main():
    results_dir = _find_results_dir()
    print(f"Re-scoring recon baselines in PHYSICAL units (test window).")
    print(f"  results_dir = {results_dir}\n")

    data_by_seed = {s: bc.build_prepared_data(seed=s) for s in SEEDS}

    rows: List[Dict] = []
    for method in METHODS:
        mdir = results_dir / f"recon_{method}"
        if not mdir.exists():
            print(f"  (missing {mdir.name}; skip)"); continue
        for seed in SEEDS:
            data = data_by_seed[seed]
            for cid in CASES:
                npz = mdir / f"seed{seed}" / f"recon_{method}_{cid}.npz"
                if not npz.exists():
                    print(f"  (missing {npz.relative_to(results_dir)}; skip)"); continue
                arr = np.load(npz)
                rm = _recon_phys_for_case(data, cid, arr["pred"])
                rows.append({"method": method, "seed": seed, "case": cid, **rm})
                print(f"  [{method}|seed{seed}|{cid}] "
                      f"recon_rmse_phys={rm['recon_rmse_phys']:.6e}  "
                      f"nrmse={rm['recon_nrmse_phys']:.4f}")

    out_csv = results_dir / "recon_rescored_physical.csv"
    fields = ["method", "seed", "case", "recon_rmse_phys", "recon_nrmse_phys", "n_test"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    print("\n=== mean +/- std over seeds (physical units), per method x case ===")
    summ_csv = results_dir / "recon_rescored_physical_summary.csv"
    summ_rows = []
    for method in METHODS:
        for cid in CASES:
            vals = [r["recon_rmse_phys"] for r in rows
                    if r["method"] == method and r["case"] == cid]
            nv = [r["recon_nrmse_phys"] for r in rows
                  if r["method"] == method and r["case"] == cid]
            if not vals:
                continue
            rec = {"method": method, "case": cid,
                   "recon_rmse_phys_mean": float(np.mean(vals)),
                   "recon_rmse_phys_std": float(np.std(vals)),
                   "recon_nrmse_phys_mean": float(np.mean(nv)),
                   "recon_nrmse_phys_std": float(np.std(nv))}
            summ_rows.append(rec)
            print(f"  {method:10s} {cid:9s} "
                  f"recon_rmse_phys={rec['recon_rmse_phys_mean']:.4e} "
                  f"+/- {rec['recon_rmse_phys_std']:.1e}   "
                  f"nrmse={rec['recon_nrmse_phys_mean']:.4f}")
    with open(summ_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ_rows[0].keys()) if summ_rows else
                           ["method", "case"])
        w.writeheader(); w.writerows(summ_rows)

    print(f"\nWrote:\n  {out_csv}\n  {summ_csv}")
    print("The proposed model and the transplants already report recon_rmse in this "
          "convention through evaluate_and_plot and are not re-scored.")


if __name__ == "__main__":
    main()
