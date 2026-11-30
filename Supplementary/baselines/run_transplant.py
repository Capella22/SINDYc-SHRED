"""
Trains and evaluates the encoder transplants: DeepONet as a full encoder and decoder swap, Senseiver as an encoder-only swap, both under the SINDYc control head.
The reason for the asymmetry is given in transplant_encoders.py.

Evaluation calls evaluate_and_plot, so the control-inference metric follows the same code path as the proposed model.
Training uses train_lf_transplant, a copy of the pipeline's train_lf with an added latent-variance penalty as a secondary safeguard against latent collapse.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
for p in (str(_HERE), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import baseline_common as bc
from transplant_encoders import (build_transplant, latent_variance_stats,
                                  equation_row_max_corr)

from main_pipeline import (
    PipelineConfig, DataPreparer,
    FullReconstructionModel, evaluate_and_plot,
    sindyc_posthoc_identify, sindyc_library_names,
)


# CONFIG
@dataclass
class TransplantConfig:
    kinds: List[str] = field(default_factory=lambda: ["deeponet", "senseiver"])
    # Decoder scope: the DeepONet transplant swaps the decoder as well, the Senseiver transplant keeps the MLP decoder.
    decoder_mode_by_kind: Dict[str, str] = field(
        default_factory=lambda: {"deeponet": "native", "senseiver": "ours"})
    seeds: List[int] = field(default_factory=lambda: list(bc.DEFAULT_SEEDS))

    lf_epochs: int = 1000
    senseiver_sindy_regularization: Optional[float] = None   # None keeps the pipeline default

    # Weight of the latent-variance penalty, applied to the Senseiver transplant only.
    lambda_var: float = 10.0

    # Diagnostic thresholds used to flag a degenerate transplant.
    gate_recon_nrmse_case03: float = 0.20
    gate_max_density: float = 0.90
    gate_max_row_corr: float = 0.999

    out_root: Optional[Path] = None


# Transplant training: train_lf plus an optional latent-variance penalty.
def train_lf_transplant(model, train_ds, valid_ds, config, device, lambda_var=0.0):
    """Copy of main_pipeline.train_lf with an optional latent-variance penalty."""
    print("\n" + "=" * 60)
    print(f"Stage 1: Training LF Pathway  [{config.lf_mode}]  (transplant)")
    print("=" * 60)

    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.lf_lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)

    train_ld = DataLoader(train_ds, batch_size=config.lf_batch_size,
                          shuffle=(config.lf_mode != "sindyc_shred"))
    valid_ld = DataLoader(valid_ds, batch_size=config.lf_batch_size)

    use_sindy = (config.lf_mode == "sindyc_shred")
    dt_sindy = 1.0 / config.fs
    has_var = hasattr(model, "latent_variance_penalty") and lambda_var > 0.0

    best_loss, best_state, patience_ctr = float('inf'), None, 0
    for ep in range(config.lf_epochs):
        model.train()
        tl = sl_accum = 0.0
        for bx, bu, by in train_ld:
            bx, bu, by = bx.to(device), bu.to(device), by.to(device)

            pred = model(bx)
            l_recon = F.mse_loss(pred, by)

            l_sindy = torch.tensor(0.0, device=device)
            z_batch = model.encode(bx) if (use_sindy or has_var) else None
            if use_sindy:
                pf = 2
                u_batch = bu[:, -1, :]
                if z_batch.shape[0] >= pf + 2:
                    z_current = z_batch[1:-pf]
                    z_target = z_batch[1 + pf:]
                    u_current = u_batch[1:-pf]
                    n_euler_steps = 5
                    dt_sub = dt_sindy * pf / n_euler_steps
                    z_pred = z_current
                    for _ in range(n_euler_steps):
                        dz = model.sindy_predict_dz(z_pred, u_current)
                        z_pred = z_pred + dt_sub * dz
                    l_sindy = F.mse_loss(z_pred, z_target)

            sindy_weight = config.sindy_regularization if use_sindy else 0.0
            loss = l_recon + sindy_weight * l_sindy
            if has_var:
                loss = loss + lambda_var * model.latent_variance_penalty(z_batch)

            opt.zero_grad()
            if not torch.isfinite(loss):
                model.zero_grad(set_to_none=True)
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tl += l_recon.item() * len(bx)
            sl_accum += float(l_sindy) * len(bx)

        tl /= len(train_ds); sl_accum /= len(train_ds)

        if use_sindy and (ep + 1) % config.sindy_thres_epoch == 0:
            model.apply_sindy_threshold(config.sindy_threshold)
            model.eval()
            with torch.no_grad():
                z_all = model.encode(train_ds.X.to(device))
                u_all = train_ds.U[:, -1, :].to(device)
                if z_all.shape[0] >= 3:
                    dz_dt_all = (z_all[2:] - z_all[:-2]) / (2.0 * dt_sindy)
                    model.stls_refit(z_all[1:-1], dz_dt_all, u_all[1:-1])
            model.train()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for bx, bu, by in valid_ld:
                bx, by = bx.to(device), by.to(device)
                vl += F.mse_loss(model(bx), by).item() * len(bx)
        vl /= len(valid_ds)
        sched.step(vl)

        if vl < best_loss:
            best_loss = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1

        if (ep + 1) % 50 == 0 or ep == 0:
            extra = f" sindy={sl_accum:.6f}" if use_sindy else ""
            print(f"  Epoch {ep+1:4d}: train={tl:.6f} valid={vl:.6f} "
                  f"(best={best_loss:.6f}){extra}")
        if patience_ctr >= config.lf_patience:
            print(f"  Early stopping at epoch {ep+1}")
            break

    model.load_state_dict(best_state)
    model = model.to(device)
    print(f"  Best validation loss: {best_loss:.6f}")
    return model


def _build_cfg(seed: int, kind: str, tcfg: TransplantConfig) -> PipelineConfig:
    opts = dict(bc.BASELINE_CFG)
    opts["seed"] = seed
    opts["lf_epochs"] = tcfg.lf_epochs
    if kind == "senseiver" and tcfg.senseiver_sindy_regularization is not None:
        opts["sindy_regularization"] = tcfg.senseiver_sindy_regularization
    return PipelineConfig(**opts)


def _train_transplant_once(kind: str, tcfg: TransplantConfig, seed: int, device):
    cfg = _build_cfg(seed, kind, tcfg)
    np.random.seed(seed)
    torch.manual_seed(seed)

    prep = DataPreparer(cfg).load_and_prepare()
    decoder_mode = tcfg.decoder_mode_by_kind.get(kind, "native")

    lf_model = build_transplant(
        kind, n_sensors=cfg.n_pmu_observed, state_dim=cfg.n_pmu_total,
        latent_dim=cfg.latent_dim, control_dim=cfg.control_dim, lags=cfg.lags,
        decoder_mode=decoder_mode, dropout=cfg.dropout,
        sindy_poly_order=cfg.sindy_poly_order,
        sindy_include_cross_terms=cfg.sindy_include_cross_terms,
    )
    n_params = sum(p.numel() for p in lf_model.parameters())
    print(f"  [{kind}] transplant params: {n_params:,}  decoder_mode={lf_model.decoder_mode} "
          f"({'full swap' if kind == 'deeponet' else 'encoder-only'})")

    lam_var = tcfg.lambda_var if kind == "senseiver" else 0.0
    train_lf_transplant(lf_model, prep.lf_train, prep.lf_valid, cfg, device,
                        lambda_var=lam_var)
    prep.lf_preds_all = prep._compute_lf_preds(lf_model, device)

    full_model = FullReconstructionModel(
        lf_model=lf_model, sensor_indices=prep.sensor_locs,
        n_total=cfg.n_pmu_total, t_hf=cfg.t_hf, n_peel_layers=0,
        hf_conv_channels=cfg.hf_conv_channels, hf_conv_kernel=cfg.hf_conv_kernel,
        hf_mlp_hidden=cfg.hf_mlp_hidden, dropout=cfg.dropout,
    ).to(device)
    return full_model, prep, cfg, decoder_mode


# Diagnostics.
def _control_operator_condB(coeffs: np.ndarray, cfg) -> float:
    """Condition number of B, the control-term rows of the discovered coefficient matrix."""
    try:
        names = sindyc_library_names(cfg.latent_dim, cfg.control_dim,
                                     cfg.sindy_poly_order, False,
                                     cfg.sindy_include_cross_terms)
        u_set = {f"u{k}" for k in range(cfg.control_dim)}
        u_rows = [i for i, nm in enumerate(names) if str(nm) in u_set]
        if not u_rows:
            return float("nan")
        B = np.asarray(coeffs)[u_rows, :].T          # [latent_dim, n_u]
        return float(np.linalg.cond(B))
    except Exception:
        return float("nan")


def _collapse_diagnostics(kind, tcfg, lf_model, prep, cfg, device, per_case):
    diag = {}
    try:
        with torch.no_grad():
            z = lf_model.encode(prep.lf_train.X.to(device))
        diag.update(latent_variance_stats(z))
    except Exception as e:
        diag["z_var_error"] = str(e)
    try:
        ctrl_train = prep.lf_train.U[:, -1, :].detach().cpu().numpy()
        _, _, sindy_info = sindyc_posthoc_identify(
            lf_model, prep.lf_train, ctrl_train, cfg, device)
        coeffs = np.asarray(sindy_info["coefficients"])
        diag["n_active"] = int(sindy_info["n_active"])
        diag["n_total"] = int(sindy_info["n_total"])
        diag["density"] = float(sindy_info["n_active"] / max(1, sindy_info["n_total"]))
        diag["cond_B"] = _control_operator_condB(coeffs, cfg)
        # The equations are the columns of Xi, so it is transposed to put one equation per row.
        diag["eq_row_max_corr"] = equation_row_max_corr(coeffs.T)
    except Exception as e:
        diag["sindy_diag_error"] = str(e)

    h = per_case.get(bc.HEADLINE_CASE, {})
    diag["case03_recon_nrmse"] = float(h.get("recon_nrmse_mean", np.nan))
    diag["case03_ctrlmax"] = float(h.get("ctrlmax", np.nan))

    checks = {
        "recon_nrmse_ok": diag.get("case03_recon_nrmse", np.inf) <= tcfg.gate_recon_nrmse_case03,
        "density_ok": diag.get("density", 1.0) <= tcfg.gate_max_density,
        "no_dup_rows_ok": (np.isnan(diag.get("eq_row_max_corr", np.nan))
                           or diag.get("eq_row_max_corr", 1.0) <= tcfg.gate_max_row_corr),
    }
    diag["checks"] = checks
    diag["PASS"] = bool(all(checks.values()))
    print(f"  [{kind}] diagnostics: recon_nrmse(case03)={diag.get('case03_recon_nrmse'):.4f} "
          f"density={diag.get('density', float('nan')):.3f} "
          f"row_corr={diag.get('eq_row_max_corr', float('nan')):.3f} "
          f"condB={diag.get('cond_B', float('nan')):.2e} "
          f"z_var_min={diag.get('z_var_min', float('nan')):.2e} "
          f"=> {'PASS' if diag['PASS'] else 'FAIL'} {checks}")
    return diag


# Per-seed driver.
def _extract_per_case(metrics: Dict) -> Dict[str, Dict]:
    out = {}
    for cid, cm in metrics.get("per_case", {}).items():
        per_ch = cm.get("ctrl_infer_rmse_per_ch", {})
        out[cid] = {
            "ctrlmax": float(max(per_ch.values())) if per_ch else float("nan"),
            "per_ch_rmse": {int(k): float(v) for k, v in per_ch.items()},
            "ctrl_active_rmse": float(cm.get("ctrl_infer_rmse", np.nan)),
            "recon_rmse": float(cm.get("recon_rmse", np.nan)),
            "recon_nrmse_mean": float(cm.get("recon_nrmse_mean", np.nan)),
            "latent_rollout_rmse": float(cm.get("latent_rollout_rmse", np.nan)),
        }
    return out


def run_kind(kind: str, tcfg: TransplantConfig):
    decoder_mode = tcfg.decoder_mode_by_kind.get(kind, "native")
    method_name = f"transplant_{kind}_{decoder_mode}"

    def run_one(seed: int, run_dir: Path):
        device = PipelineConfig(**{**bc.BASELINE_CFG, "seed": seed}).resolve_device()
        t0 = time.time()
        full_model, prep, cfg, dmode = _train_transplant_once(kind, tcfg, seed, device)
        cfg.output_dir = str(run_dir)
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        metrics = evaluate_and_plot(full_model, prep, cfg, device, run_dir)
        per_case = _extract_per_case(metrics)

        diag = _collapse_diagnostics(kind, tcfg, full_model.lf_model, prep, cfg,
                                     device, per_case)

        bc.save_json(run_dir, f"{method_name}_metrics",
                     {"per_case": {k: {kk: vv for kk, vv in v.items()
                                       if kk != "per_ch_rmse"}
                                   for k, v in per_case.items()},
                      "diagnostics": diag,
                      "train_time_s": round(time.time() - t0, 1)})
        extra = {"kind": kind, "decoder_mode": dmode,
                 "swap": ("full" if kind == "deeponet" else "encoder_only"),
                 "diag_PASS": diag.get("PASS"),
                 "n_active": diag.get("n_active"), "density": diag.get("density"),
                 "cond_B": diag.get("cond_B"), "eq_row_max_corr": diag.get("eq_row_max_corr"),
                 "z_var_min": diag.get("z_var_min")}
        return per_case, extra

    bc.run_seeded(method_name, run_one, seeds=tcfg.seeds,
                  out_root=tcfg.out_root or bc.RESULTS_ROOT)


def main(tcfg: TransplantConfig = None):
    tcfg = tcfg or TransplantConfig()
    for kind in tcfg.kinds:
        run_kind(kind, tcfg)


if __name__ == "__main__":
    main(TransplantConfig())
