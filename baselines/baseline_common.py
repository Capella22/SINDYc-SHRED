"""
Shared harness for the baseline comparisons: the DMD family, the reconstruction baselines and the encoder transplants.
baselines/ sits one level under the project root, which holds main_pipeline.py and data/.

Every baseline imports the pipeline's DataPreparer, so the scaler, the splits, the control alignment and the sensor locations are identical to the main pipeline.
The control-inference metric is computed only by ctrl_rmse_from_arrays, so it is defined identically for every method.
Nothing here trains a model; each baseline script owns its own.
"""
from __future__ import annotations

import sys
import gc
import csv
import json
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Callable, Tuple

import numpy as np

try:
    import torch
except Exception:  # torch is optional for the numpy-only baselines
    torch = None

# Headless matplotlib, set before main_pipeline imports pyplot.
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


# Project-root discovery and import of the pipeline objects.
_THIS = Path(__file__).resolve()
PROJECT_ROOT = _THIS.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main_pipeline import (   # noqa: E402
    PipelineConfig,
    DataPreparer,
    CONTROL_CHANNEL_MAP,
    CONTROL_LOAD_MAP,
)

# Experiment constants, matching ablation_common.BASELINE.
BASELINE_CFG = dict(
    case_ids=["case01", "case02", "case03", "case0102"],
    measurement_type=["frequency", "voltage_magnitude"],
    n_observed=15, latent_dim=17, lags=10, control_dim=5,
    sindy_poly_order=1, lf_mode="sindyc_shred", lf_epochs=1000,
    enable_hf=False, t_start=10.0, data_dir=str(PROJECT_ROOT / "data"),
)

HEADLINE_CASE = "case03"            # Test 2: 0.63 Hz, near the 0.639 Hz interarea mode
MEAN_CASES = ["case01", "case02", "case03"]
DEFAULT_SEEDS = [0]                 # input seed here

# Control channel index -> physical source label.
# u2 -> Source 1, u1 -> Source 2, u0 -> Source 3, u3 -> G 01, u4 -> G 09.
ORDERED_CHANNELS: List[Tuple[int, str]] = [
    (2, "Source 1"),
    (1, "Source 2"),
    (0, "Source 3"),
    (3, "G 01"),
    (4, "G 09"),
]

RESULTS_ROOT = PROJECT_ROOT / "results" / "baselines"


# Logging: duplicate stdout to the console and a per-run log file.
class Tee:
    """Duplicate stdout and stderr to a log file, restoring on close()."""
    def __init__(self, filepath: Path):
        filepath.parent.mkdir(parents=True, exist_ok=True)
        self.terminal = sys.stdout
        self.log = open(filepath, "a")
        self._closed = False

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        if not self._closed:
            try:
                self.log.close()
            finally:
                self._closed = True


def start_tee(run_dir: Path, tag: str) -> Tuple[Tee, object]:
    """Tee stdout to run_dir/log_<tag>_<timestamp>.txt and return (tee, old_stdout)."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    tee = Tee(run_dir / f"log_{tag}_{stamp}.txt")
    old = sys.stdout
    sys.stdout = tee
    return tee, old


def stop_tee(tee: Tee, old_stdout):
    sys.stdout = old_stdout
    tee.close()


# Data bridge: build the prepared data once and expose the per-case arrays.
@dataclass
class PreparedData:
    """Thin wrapper around a fully-built DataPreparer for baseline consumption."""
    prep: object
    cfg: PipelineConfig
    device: object

    @property
    def scaler(self):
        return self.prep.scaler

    @property
    def sensor_locs(self) -> np.ndarray:
        return self.prep.sensor_locs

    @property
    def dt(self) -> float:
        return self.prep.dt

    @property
    def fs(self) -> float:
        return self.prep.fs

    @property
    def n_state(self) -> int:
        return self.cfg.n_pmu_total

    @property
    def n_obs(self) -> int:
        return self.cfg.n_pmu_observed

    def case(self, case_id: str) -> Dict:
        """Per-case dict from DataPreparer.per_case: case_in, case_ctrl, case_out, ctrl_aligned, ctrl_3d, x_full_scaled, x_smooth_scaled, time and the split sizes."""
        return self.prep.per_case[case_id]


def build_prepared_data(overrides: Optional[dict] = None,
                        seed: int = 0) -> PreparedData:
    """Construct a PipelineConfig from BASELINE_CFG plus overrides and run DataPreparer.

    This is the only source of prepared data for the baselines, so the preprocessing is identical to the main pipeline.
    """
    opts = dict(BASELINE_CFG)
    if overrides:
        opts.update(overrides)
    opts["seed"] = seed
    cfg = PipelineConfig(**opts)

    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)

    device = cfg.resolve_device()
    prep = DataPreparer(cfg).load_and_prepare()   # sets cfg.n_pmu_total / n_pmu_observed / fs
    return PreparedData(prep=prep, cfg=cfg, device=device)


# Control-inference metric.
def ctrl_rmse_from_arrays(u_true: np.ndarray,
                          u_inferred: np.ndarray,
                          control_dim: int = 5) -> Dict:
    """Per-channel control-inference RMSE and its maximum across channels.

    The RMSE is taken over the full trajectory for each channel and ctrlmax is the maximum over the control channels; the per-channel correlation is returned as a diagnostic.

    Args:
        u_true:     [T, control_dim] ground-truth control, in normalized units.
        u_inferred: [T, control_dim] inferred control, same units and alignment.
    """
    u_true = np.asarray(u_true)
    u_inferred = np.asarray(u_inferred)
    T = min(len(u_true), len(u_inferred))
    u_true = u_true[:T]
    u_inferred = u_inferred[:T]

    per_ch_rmse: Dict[int, float] = {}
    per_ch_corr: Dict[int, float] = {}
    per_label_rmse: Dict[str, float] = {}

    for ch in range(control_dim):
        ut = u_true[:, ch]
        ui = u_inferred[:, ch]
        err = ut - ui
        rmse = float(np.sqrt(np.mean(err ** 2)))
        per_ch_rmse[ch] = rmse
        if np.std(ut) > 1e-10 and np.std(ui) > 1e-10:
            per_ch_corr[ch] = float(np.corrcoef(ui, ut)[0, 1])
        else:
            per_ch_corr[ch] = 0.0

    for ch, label in ORDERED_CHANNELS:
        if ch < control_dim:
            per_label_rmse[label] = per_ch_rmse[ch]

    ctrlmax_ch = max(per_ch_rmse, key=per_ch_rmse.get)
    ctrlmax = per_ch_rmse[ctrlmax_ch]
    ch2label = {ch: lab for ch, lab in ORDERED_CHANNELS}
    ctrlmax_label = ch2label.get(ctrlmax_ch, f"ch{ctrlmax_ch}")

    return {
        "per_ch_rmse": per_ch_rmse,
        "per_ch_corr": per_ch_corr,
        "per_label_rmse": per_label_rmse,
        "ctrlmax": float(ctrlmax),
        "ctrlmax_label": ctrlmax_label,
    }


def save_control_inference_csv(run_dir: Path, case_id: str,
                               time_axis: np.ndarray,
                               u_true: np.ndarray,
                               u_inferred: np.ndarray,
                               control_dim: int = 5) -> Path:
    """Write a CSV in the schema the main pipeline uses (09_control_inference_<case>.csv), with columns time, u{k}_true and u{k}_inferred, so baseline and pipeline outputs can be plotted by the same script."""
    import pandas as pd
    T = min(len(time_axis), len(u_true), len(u_inferred))
    df = {"time": np.asarray(time_axis)[:T]}
    for k in range(control_dim):
        df[f"u{k}_true"] = np.asarray(u_true)[:T, k]
        df[f"u{k}_inferred"] = np.asarray(u_inferred)[:T, k]
    out = run_dir / f"09_control_inference_{case_id}.csv"
    pd.DataFrame(df).to_csv(out, index=False)
    return out


# Reconstruction metric.
def recon_rmse_from_arrays(x_true: np.ndarray, x_pred: np.ndarray) -> Dict:
    """Reconstruction RMSE and per-bus normalized NRMSE on the given window.

    This matches the main pipeline's recon_rmse (scaled RMSE) and recon_nrmse (per bus, normalized by the per-bus standard deviation), so comparisons must use the same test window.
    """
    x_true = np.asarray(x_true)
    x_pred = np.asarray(x_pred)
    rmse = float(np.sqrt(np.mean((x_pred - x_true) ** 2)))
    std_per = np.clip(np.std(x_true, axis=0), 1e-10, None)
    nrmse_per = np.sqrt(np.mean((x_pred - x_true) ** 2, axis=0)) / std_per
    return {
        "recon_rmse": rmse,
        "recon_nrmse_mean": float(np.mean(nrmse_per)),
        "recon_nrmse_std": float(np.std(nrmse_per)),
    }


# Result row extraction and CSV resume helpers.
def make_row(method: str, seed: int, per_case_metrics: Dict[str, Dict],
             runtime_s: float, error: str = "",
             extra: Optional[Dict] = None) -> Dict:
    """Flatten the per-case metrics into a single CSV row."""
    row = {"method": method, "seed": seed,
           "runtime_s": round(runtime_s, 1), "error": error}

    for cid, cm in per_case_metrics.items():
        if "ctrlmax" in cm:
            row[f"{cid}_ctrlmax"] = cm["ctrlmax"]
        if "ctrl_active_rmse" in cm:
            row[f"{cid}_ctrl_active"] = cm["ctrl_active_rmse"]
        if "recon_rmse" in cm:
            row[f"{cid}_recon"] = cm["recon_rmse"]
        if "recon_nrmse_mean" in cm:
            row[f"{cid}_recon_nrmse"] = cm["recon_nrmse_mean"]

    h = per_case_metrics.get(HEADLINE_CASE, {})
    if "ctrlmax" in h:
        row["case03_ctrlmax"] = h["ctrlmax"]
    if "per_ch_rmse" in h:
        for ch, v in h["per_ch_rmse"].items():
            row[f"case03_ch{ch}"] = float(v)

    mt = [per_case_metrics[c]["ctrlmax"] for c in MEAN_CASES
          if c in per_case_metrics and "ctrlmax" in per_case_metrics[c]]
    if mt:
        row["mean_tests_ctrlmax"] = float(np.mean(mt))

    if extra:
        row.update(extra)
    return row


def _key(v):
    try:
        return round(float(v), 8)
    except Exception:
        return str(v)


def _is_ok(r) -> bool:
    return str(r.get("error", "")).strip().lower() in ("", "nan", "none")


def load_rows(csv_path: Path) -> List[dict]:
    p = Path(csv_path)
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def done_set(rows: List[dict], key_fields: Tuple[str, ...]) -> set:
    """Set of completed key tuples among the successful rows."""
    out = set()
    for r in rows:
        if not _is_ok(r):
            continue
        try:
            out.add(tuple(_key(r[k]) for k in key_fields))
        except Exception:
            pass
    return out


def write_rows(csv_path: Path, rows: List[dict]):
    fields = sorted({k for r in rows for k in r})
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def append_row(csv_path: Path, row: dict, all_rows: List[dict]):
    """Append a row to the in-memory list and rewrite the CSV."""
    all_rows.append(row)
    write_rows(csv_path, all_rows)


def save_arrays(run_dir: Path, name: str, **arrays):
    """Save arrays for later plotting, one .npz per case and method."""
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / f"{name}.npz", **arrays)


def save_json(run_dir: Path, name: str, obj: dict):
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=2, default=str)


def cleanup(*objs):
    for o in objs:
        try:
            del o
        except Exception:
            pass
    if plt is not None:
        plt.close("all")
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


# Seed-loop runner with resume, used by every baseline script.
def run_seeded(method_name: str,
               run_one: Callable[[int, Path], Tuple[Dict[str, Dict], Dict]],
               seeds: List[int] = None,
               out_root: Path = None) -> Path:
    """Run `run_one(seed, run_dir) -> (per_case_metrics, extra)` for each seed, with resume, and save a results CSV under results/baselines/<method_name>/.

    `run_one` builds the data, fits the model, computes per_case_metrics (each value a dict with at least 'ctrlmax' or 'recon_rmse') and saves any arrays it needs.
    """
    seeds = seeds or DEFAULT_SEEDS
    out_dir = (out_root or RESULTS_ROOT) / method_name
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{method_name}_results.csv"

    rows = load_rows(csv_path)
    done = done_set(rows, ("method", "seed"))

    print("=" * 72)
    print(f"BASELINE: {method_name}   seeds={seeds}")
    print(f"  out_dir={out_dir}")
    print(f"  resuming: {len(done)} (method,seed) combos already OK")
    print("=" * 72)

    for seed in seeds:
        if (_key(method_name), _key(seed)) in done:
            print(f"  skip {method_name} seed={seed} (done)")
            continue

        run_dir = out_dir / f"seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        tee, old = start_tee(run_dir, f"{method_name}_seed{seed}")
        t0, err, per_case_metrics, extra = time.time(), "", {}, {}
        try:
            per_case_metrics, extra = run_one(seed, run_dir)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            import traceback
            traceback.print_exc()
        finally:
            stop_tee(tee, old)
            cleanup()

        row = make_row(method_name, seed, per_case_metrics,
                       runtime_s=time.time() - t0, error=err, extra=extra)
        append_row(csv_path, row, rows)
        status = "OK" if _is_ok(row) else f"FAILED: {err}"
        c03 = row.get("case03_ctrlmax", float("nan"))
        try:
            c03 = f"{float(c03):.4e}"
        except Exception:
            c03 = str(c03)
        print(f"  [{method_name} seed={seed}] {status}  "
              f"case03_ctrlmax={c03}  ({row['runtime_s']}s)")

    print(f"\nDone. {csv_path}")
    return csv_path
