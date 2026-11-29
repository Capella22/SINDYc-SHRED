"""
Shared harness for the SINDYc-SHRED ablations, with one sweep per process.
ablation/ sits one level under the project root, which holds main_pipeline.py and data/.

run_sweep() retrains for every (value, seed) and covers the knobs that change the trained model: lags, latent_dim, n_observed, sindy_regularization.
run_sweep_trainonce() trains one model per seed and re-evaluates across values, for the knobs applied after training: sindy_posthoc_threshold, sindy_window_size, noise_std.
Both modes skip any (value, seed) already present and successful in the results CSV.
noise_std requires PipelineConfig.noise_std and the evaluation-time noise block in the main pipeline.
"""
from __future__ import annotations
import sys, gc, time, csv
from pathlib import Path
import numpy as np

try:
    import torch
except Exception:
    torch = None

# Headless backend, set before main_pipeline imports pyplot.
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

RESULTS_ROOT = PROJECT_ROOT / "results" / "ablations"

from main_pipeline import (
    PipelineConfig, run_pipeline,
    DataPreparer, SHREDNet, FullReconstructionModel,
    train_lf, evaluate_and_plot,
)

# Configuration all sweeps start from; each sweep varies a single field.
BASELINE = dict(
    case_ids=["case01", "case02", "case03", "case0102"],
    measurement_type=["frequency", "voltage_magnitude"],
    n_observed=15, latent_dim=17, lags=10, control_dim=5,
    sindy_poly_order=1, lf_mode="sindyc_shred", lf_epochs=1000,
    enable_hf=False, t_start=10.0, data_dir=str(PROJECT_ROOT / "data"),
)

HEADLINE_CASE = "case03"
MEAN_CASES = ["case01", "case02", "case03"]


# Metric extraction
def _case_ctrl_max(cm):
    per_ch = cm.get("ctrl_infer_rmse_per_ch", {})
    return float(max(per_ch.values())) if per_ch else float("nan")

def extract_row(metrics):
    per_case = metrics.get("per_case", {})
    row = {}
    for cid, cm in per_case.items():
        row[f"{cid}_ctrlmax"]     = _case_ctrl_max(cm)
        row[f"{cid}_ctrl_active"] = float(cm.get("ctrl_infer_rmse", np.nan))
        row[f"{cid}_rollout"]     = float(cm.get("latent_rollout_rmse", np.nan))
        row[f"{cid}_recon"]       = float(cm.get("recon_rmse", np.nan))
    h = per_case.get(HEADLINE_CASE, {})
    for k, v in h.get("ctrl_infer_rmse_per_ch", {}).items():
        row[f"{HEADLINE_CASE}_ch{k}"] = float(v)
    row["case03_ctrlmax"] = _case_ctrl_max(h)
    mt = [_case_ctrl_max(per_case[c]) for c in MEAN_CASES if c in per_case]
    row["mean_tests_ctrlmax"] = float(np.mean(mt)) if mt else float("nan")
    am = [_case_ctrl_max(cm) for cm in per_case.values()]
    row["mean_all_ctrlmax"] = float(np.mean(am)) if am else float("nan")
    row["sindy_mse"] = float(metrics.get("sindy_mse", np.nan))
    return row


# Resume helpers
def _key(v):
    try: return round(float(v), 8)
    except Exception: return str(v)

def _is_ok(r):
    return str(r.get("error", "")).strip().lower() in ("", "nan", "none")

def _load_rows(csv_path):
    p = Path(csv_path)
    if not p.exists(): return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))

def _done_set(rows, swept_field):
    out = set()
    for r in rows:
        if not _is_ok(r): continue
        v = r.get(swept_field, "")
        if v in ("", None): continue
        try: out.add((_key(v), int(float(r["seed"]))))
        except Exception: pass
    return out

def _write_rows(csv_path, rows):
    fields = sorted({k for r in rows for k in r})
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

def _cleanup(*objs):
    for o in objs:
        try: del o
        except Exception: pass
    if plt is not None: plt.close("all")
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


# Full retrain
def _run_one_full(swept_field, value, seed, out_dir, extra_overrides):
    overrides = dict(BASELINE)
    if extra_overrides: overrides.update(extra_overrides)
    overrides[swept_field] = value
    overrides["seed"] = seed
    tag = f"{swept_field}={value}_seed{seed}".replace("/", "_").replace(" ", "")
    overrides["output_dir"] = str(Path(out_dir) / tag)
    cfg = PipelineConfig(**overrides)

    _so, _se = sys.stdout, sys.stderr
    t0, err, row = time.time(), "", {}
    try:
        _, _, metrics = run_pipeline(cfg)
        row = extract_row(metrics)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    finally:
        sys.stdout, sys.stderr = _so, _se
        _cleanup()
    return {swept_field: value, "seed": seed,
            "runtime_s": round(time.time() - t0, 1), "error": err, **row}

def run_sweep(param_name, swept_field, values, seeds,
              out_root=RESULTS_ROOT, extra_overrides=None):
    out_dir = Path(out_root) / f"ablation_{param_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"ablation_{param_name}_results.csv"
    rows = _load_rows(csv_path)
    done = _done_set(rows, swept_field)

    print("=" * 70)
    print(f"ABLATION (full-retrain): {param_name}  field='{swept_field}'")
    print(f"  values={list(values)}  seeds={list(seeds)}")
    print(f"  resuming: {len(done)} combos already done  ->  {csv_path}")
    print("=" * 70)

    for value in values:
        for seed in seeds:
            if (_key(value), int(seed)) in done:
                print(f"  skip {swept_field}={value} seed={seed} (done)")
                continue
            row = _run_one_full(swept_field, value, seed, out_dir, extra_overrides)
            rows.append(row); _write_rows(csv_path, rows)
            print(f"  [{swept_field}={value} seed={seed}] "
                  f"{'OK' if _is_ok(row) else 'FAILED: ' + row['error']}  "
                  f"case03_ctrlmax={row.get('case03_ctrlmax', float('nan')):.4e}  "
                  f"({row['runtime_s']}s)")
    print(f"\nDone. {csv_path}")
    return csv_path


# Train once
def _train_model_once(cfg, device):
    """Build and train the model as run_pipeline does, without evaluation."""
    np.random.seed(cfg.seed)
    if torch is not None: torch.manual_seed(cfg.seed)
    prep = DataPreparer(cfg).load_and_prepare()         # sets cfg.n_pmu_* / cfg.fs
    lf_model = SHREDNet(
        n_sensors=cfg.n_pmu_observed, state_dim=cfg.n_pmu_total,
        latent_dim=cfg.latent_dim, control_dim=cfg.control_dim,
        hidden_size=cfg.lstm_hidden, n_layers=cfg.lstm_layers,
        decoder_hidden=cfg.decoder_hidden, dropout=cfg.dropout,
        mode=cfg.lf_mode, sindy_poly_order=cfg.sindy_poly_order,
        sindy_include_sine=cfg.sindy_include_sine,
        sindy_include_cross_terms=cfg.sindy_include_cross_terms,
    )
    train_lf(lf_model, prep.lf_train, prep.lf_valid, cfg, device)
    prep.lf_preds_all = prep._compute_lf_preds(lf_model, device)
    n_peel = cfg.n_peel_layers if cfg.enable_hf else 0
    full_model = FullReconstructionModel(
        lf_model=lf_model, sensor_indices=prep.sensor_locs,
        n_total=cfg.n_pmu_total, t_hf=cfg.t_hf, n_peel_layers=n_peel,
        hf_conv_channels=cfg.hf_conv_channels, hf_conv_kernel=cfg.hf_conv_kernel,
        hf_mlp_hidden=cfg.hf_mlp_hidden, dropout=cfg.dropout,
    ).to(device)
    return full_model, prep

def run_sweep_trainonce(param_name, swept_field, values, seeds,
                        out_root=RESULTS_ROOT, extra_overrides=None):
    out_dir = Path(out_root) / f"ablation_{param_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"ablation_{param_name}_results.csv"
    rows = _load_rows(csv_path)
    done = _done_set(rows, swept_field)

    print("=" * 70)
    print(f"ABLATION (train-once): {param_name}  field='{swept_field}'")
    print(f"  values={list(values)}  seeds={list(seeds)}")
    print(f"  resuming: {len(done)} combos already done  ->  {csv_path}")
    print("=" * 70)

    for seed in seeds:
        missing = [v for v in values if (_key(v), int(seed)) not in done]
        if not missing:
            print(f"  seed {seed}: all values done, skip (no training needed)")
            continue

        base = dict(BASELINE)
        if extra_overrides: base.update(extra_overrides)
        base["seed"] = seed
        base["output_dir"] = str(out_dir / f"_trainbase_seed{seed}")
        cfg = PipelineConfig(**base)
        device = cfg.resolve_device()

        _so, _se = sys.stdout, sys.stderr
        full_model = prep = None
        try:
            print(f"\n  seed {seed}: training once, then {len(missing)} evals: {missing}")
            t_train = time.time()
            full_model, prep = _train_model_once(cfg, device)
            clean_casein = {cid: prep.per_case[cid]["case_in"].copy() for cid in cfg.case_ids}
            sys.stdout, sys.stderr = _so, _se
            print(f"    trained in {time.time() - t_train:.0f}s")

            for v in missing:
                t0, err, row = time.time(), "", {}
                try:
                    for cid in cfg.case_ids:
                        prep.per_case[cid]["case_in"] = clean_casein[cid].copy()
                    setattr(cfg, swept_field, v)
                    cfg.output_dir = str(out_dir / f"{swept_field}={v}_seed{seed}")
                    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
                    metrics = evaluate_and_plot(full_model, prep, cfg, device, cfg.output_dir)
                    row = extract_row(metrics)
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                finally:
                    if plt is not None: plt.close("all")
                    sys.stdout, sys.stderr = _so, _se
                r = {swept_field: v, "seed": seed,
                     "runtime_s": round(time.time() - t0, 1), "error": err, **row}
                rows.append(r); _write_rows(csv_path, rows)
                print(f"    [{swept_field}={v} seed={seed}] "
                      f"{'OK' if _is_ok(r) else 'FAILED: ' + err}  "
                      f"case03_ctrlmax={r.get('case03_ctrlmax', float('nan')):.4e}  "
                      f"({r['runtime_s']}s)")
        except Exception as e:
            sys.stdout, sys.stderr = _so, _se
            for v in missing:
                rows.append({swept_field: v, "seed": seed,
                             "error": f"TRAIN {type(e).__name__}: {e}"})
            _write_rows(csv_path, rows)
            print(f"  seed {seed}: TRAINING FAILED: {e}")
        finally:
            sys.stdout, sys.stderr = _so, _se
            _cleanup(full_model, prep)

    print(f"\nDone. {csv_path}")
    return csv_path
