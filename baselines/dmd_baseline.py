"""
DMDc: dynamic mode decomposition with control, built on PyDMD.

The full 78-channel state is observed, x_{k+1} = A x_k + B u_k is fit on the training windows pooled across cases, and the forcing is recovered on each case's full trajectory by inverting B.
Inversion uses PyDMD's reduced operators: with z = Ur^T x and Btilde = Ur^T B, u_hat_k = (Btilde^T Btilde + lam I)^-1 Btilde^T (z_{k+1} - Atilde z_k) is an exact discrete one-step inverse.
The Tikhonov parameter is scale-dependent and should be swept before reporting.
pydmd.DMDc is deterministic, so its results are identical across seeds.
"""
from __future__ import annotations

import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import baseline_common as bc

try:
    from pydmd import DMDc
    _PYDMD_OK = True
except Exception as _e:
    _PYDMD_OK = False
    _PYDMD_ERR = _e


# CONFIG
@dataclass
class DMDConfig:
    seeds: List[int] = field(default_factory=lambda: list(bc.DEFAULT_SEEDS))
    cases: List[str] = field(default_factory=lambda: list(bc.BASELINE_CFG["case_ids"]))
    state_domain: str = "full"               # "full" (78 channels) or "observed" (30)

    svd_rank: int = -1                        # -1: no truncation
    svd_rank_omega: int = -1                  # rank of the augmented [X; U] snapshots
    tikhonov_lambda: float = 10.0             # scale-dependent; sweep before reporting

    out_root: Optional[Path] = None


# Per-case arrays and pooled training snapshots.
def _case_arrays(data: bc.PreparedData, case_id: str, state_domain: str
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    pc = data.case(case_id)
    lags = data.cfg.lags
    n_usable = len(pc["ctrl_aligned"])
    x_state_full = pc["x_smooth_scaled"][lags - 1: lags - 1 + n_usable]
    U = pc["ctrl_aligned"]
    t_axis = pc["time"][lags - 1: lags - 1 + n_usable]
    X = x_state_full[:, data.sensor_locs] if state_domain == "observed" else x_state_full
    return (np.asarray(X), np.asarray(U), np.asarray(t_axis),
            int(pc["n_train"]), int(pc["n_valid"]))


def _pooled_train_snapshots(data, cases, state_domain):
    """Concatenate the training-window full-state snapshots and control of every case.

    Returns X_pool [n, M] with time along the columns, and U_pool [l, M].
    """
    Xs, Us, bounds, col = [], [], [], 0
    for cid in cases:
        X, U, _, n_train, _ = _case_arrays(data, cid, state_domain)
        Xs.append(X[:n_train].T); Us.append(U[:n_train].T)
        col += n_train; bounds.append(col)
    return np.concatenate(Xs, axis=1), np.concatenate(Us, axis=1), bounds[:-1]


# Control inference in PyDMD's reduced space.
def _infer_control_reduced(basis, Atilde, B_full, X_case, lam):
    """u_hat = (Bt^T Bt + lam I)^-1 Bt^T (z_{k+1} - A z_k),  z = Ur^T x."""
    Ur = np.asarray(basis).real
    A = np.asarray(Atilde).real
    Bf = np.asarray(B_full).real
    Xc = np.asarray(X_case, dtype=np.float64)
    Z = Xc @ Ur                                    # [T, r]
    Bt = Ur.T @ Bf                                 # [r, l]
    Bt_pinv = np.linalg.solve(Bt.T @ Bt + lam * np.eye(Bt.shape[1]), Bt.T)
    resid = Z[1:] - Z[:-1] @ A.T                   # [T-1, r]
    return resid @ Bt_pinv.T                        # [T-1, l]


# Per-seed driver.
def run_dmdc(cfg: DMDConfig, seed: int, run_dir: Path):
    data = bc.build_prepared_data(seed=seed)
    X_pool, U_pool, junctions = _pooled_train_snapshots(data, cfg.cases, cfg.state_domain)
    print(f"  [dmdc] pooled-train snapshots X={X_pool.shape} U={U_pool.shape} "
          f"(junctions {junctions}; boundary pairs negligible)")

    dmdc = DMDc(svd_rank=cfg.svd_rank, svd_rank_omega=cfg.svd_rank_omega)
    dmdc.fit(X_pool, U_pool[:, : X_pool.shape[1] - 1])

    basis = dmdc.basis
    Atilde = dmdc.operator.as_numpy_array
    B_full = dmdc.B
    Bt = np.asarray(basis).real.T @ np.asarray(B_full).real
    cond_B = float(np.linalg.cond(Bt))
    print(f"  [dmdc] basis r={np.asarray(basis).shape[1]}  condB_reduced={cond_B:.3e}")

    per_case_metrics: Dict[str, Dict] = {}
    extra_diag: Dict[str, float] = {}
    for cid in cfg.cases:
        X, U, t_axis, n_train, n_valid = _case_arrays(data, cid, cfg.state_domain)
        u_hat = _infer_control_reduced(basis, Atilde, B_full, X, cfg.tikhonov_lambda)
        U_cmp = U[: len(u_hat)]; t_cmp = t_axis[: len(u_hat)]
        m = bc.ctrl_rmse_from_arrays(U_cmp, u_hat, control_dim=data.cfg.control_dim)
        ts = n_train + n_valid
        testwin = (bc.ctrl_rmse_from_arrays(U_cmp[ts:], u_hat[ts:],
                   control_dim=data.cfg.control_dim)["ctrlmax"]
                   if ts < len(u_hat) else float("nan"))
        active_chs = [bc.CONTROL_CHANNEL_MAP[ln] for ln in bc.CONTROL_LOAD_MAP[cid]]
        per_case_metrics[cid] = {
            "ctrlmax": m["ctrlmax"], "ctrlmax_label": m["ctrlmax_label"],
            "per_ch_rmse": m["per_ch_rmse"], "per_ch_corr": m["per_ch_corr"],
            "ctrlmax_testwin": testwin,
            "ctrl_active_rmse": float(m["per_ch_rmse"][active_chs[0]]),
        }
        extra_diag[f"{cid}_ctrlmax_testwin"] = testwin
        bc.save_control_inference_csv(run_dir, cid, t_cmp, U_cmp, u_hat,
                                      control_dim=data.cfg.control_dim)
        bc.save_arrays(run_dir, f"dmd_dmdc_{cid}",
                       basis=np.asarray(basis), Atilde=np.asarray(Atilde),
                       B=np.asarray(B_full), u_true=U_cmp, u_hat=u_hat, time=t_cmp,
                       cond_B=np.array([cond_B]),
                       n_train=np.array([n_train]), n_valid=np.array([n_valid]))
        print(f"  [dmdc|{cid}] ctrlmax(full)={m['ctrlmax']:.4e} ({m['ctrlmax_label']})"
              f"  ctrlmax(test)={testwin:.4e}")

    extra = {"variant": "dmdc", "state_domain": cfg.state_domain,
             "tikhonov_lambda": cfg.tikhonov_lambda, "fit_scope": "pooled_train",
             "svd_rank": cfg.svd_rank, "cond_B": cond_B, "control_capable": True}
    extra.update(extra_diag)
    return per_case_metrics, extra


def main(cfg: DMDConfig = None):
    cfg = cfg or DMDConfig()
    if not _PYDMD_OK:
        raise ImportError("pydmd is required. `pip install pydmd`. "
                          f"Original import error: {_PYDMD_ERR}")
    method_name = f"dmd_dmdc_{cfg.state_domain}"

    def run_one(seed, run_dir):
        return run_dmdc(cfg, seed, run_dir)

    bc.run_seeded(method_name, run_one, seeds=cfg.seeds,
                  out_root=cfg.out_root or bc.RESULTS_ROOT)


if __name__ == "__main__":
    main(DMDConfig())
