"""
EDMDc: extended dynamic mode decomposition with control, built on the PyKoopman DMDc regressor.

The full 78-channel state is reduced with POD, lifted through a degree-two polynomial dictionary, and fit as a linear model with control g_{k+1} = A g + B u; the forcing is recovered by inverting B.
Reducing before lifting keeps the lifted dimension small: degree two on ten POD coordinates with a bias term gives 66 observables.
The operator is fit on within-case transition pairs pooled across cases, so no cross-case pairs enter the fit.
The Tikhonov parameter is scale-aware, lam = lambda_rel * sigma_max(B)^2, because the lifted features are not normalized.
The polynomial feature map is written in numpy because the Polynomial observable of pykoopman 0.2.0 is incompatible with scikit-learn 1.0 and later.
"""
from __future__ import annotations

import sys
from itertools import combinations_with_replacement as _cwr
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import baseline_common as bc

try:
    import pykoopman as pk
    from pykoopman.regression import DMDc as PKDMDc
    _PK_OK = True
except Exception as _e:
    _PK_OK = False
    _PK_ERR = _e


# CONFIG
@dataclass
class EDMDcConfig:
    seeds: List[int] = field(default_factory=lambda: list(bc.DEFAULT_SEEDS))
    cases: List[str] = field(default_factory=lambda: list(bc.BASELINE_CFG["case_ids"]))
    state_domain: str = "full"               # "full" (78 channels) or "observed" (30)

    pod_rank: int = 10                        # POD modes retained before lifting
    poly_degree: int = 2                      # polynomial dictionary degree
    poly_include_bias: bool = True            # include the constant term

    # Rank of the DMDc regressor in the lifted space; None uses full rank.
    dmdc_svd_rank: Optional[int] = None

    # Control-inference Tikhonov parameter.
    lambda_relative: bool = True
    tikhonov_lambda: float = 1.0e-3

    out_root: Optional[Path] = None


# Polynomial lift, ordered as sklearn PolynomialFeatures.
def _poly_lift(a: np.ndarray, degree: int, include_bias: bool) -> np.ndarray:
    """Lift [N, r] to polynomial features [N, n_obs]: bias, then degree 1 up to degree d, where the degree-d terms are products with replacement and therefore include squares."""
    a = np.asarray(a, dtype=np.float64)
    n, r = a.shape
    cols = [np.ones((n, 1))] if include_bias else []
    for d in range(1, degree + 1):
        for comb in _cwr(range(r), d):
            col = np.ones(n)
            for idx in comb:
                col = col * a[:, idx]
            cols.append(col[:, None])
    return np.hstack(cols)


# Per-case arrays and pooled within-case transition pairs.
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


def _pooled_train_pairs(data, cases, state_domain):
    """Within-case transition pairs, one sample per row, with no pairs across cases."""
    Xk, Xk1, Uk = [], [], []
    for cid in cases:
        X, U, _, n_train, _ = _case_arrays(data, cid, state_domain)
        Xtr, Utr = X[:n_train], U[:n_train]
        Xk.append(Xtr[:-1]); Xk1.append(Xtr[1:]); Uk.append(Utr[:-1])
    return (np.concatenate(Xk, 0), np.concatenate(Xk1, 0), np.concatenate(Uk, 0))


# POD reduction, fit on the pooled training data.
def _fit_pod(Xk: np.ndarray, r: int):
    mean = Xk.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xk - mean, full_matrices=False)
    r = min(r, Vt.shape[0])
    return mean, Vt[:r].T                            # mean [n], U_r [n, r]


def _reduce(X, mean, U_r):
    return (np.asarray(X) - mean) @ U_r              # [., r]


# Control inference in the lifted space: discrete one-step inverse with scale-aware Tikhonov.
def _infer_control_lifted(A, B, G, cfg: EDMDcConfig):
    A = np.asarray(A).real
    B = np.asarray(B).real
    s = np.linalg.svd(B, compute_uv=False)
    smax2 = float(s[0] ** 2) if s.size else 1.0
    lam = cfg.tikhonov_lambda * smax2 if cfg.lambda_relative else cfg.tikhonov_lambda
    B_pinv = np.linalg.solve(B.T @ B + lam * np.eye(B.shape[1]), B.T)   # [l, n_obs]
    resid = G[1:] - G[:-1] @ A.T                      # [T-1, n_obs]
    return resid @ B_pinv.T, float(np.linalg.cond(B)), lam


# Per-seed driver.
def run_edmdc(cfg: EDMDcConfig, seed: int, run_dir: Path):
    data = bc.build_prepared_data(seed=seed)

    Xk, Xk1, Uk = _pooled_train_pairs(data, cfg.cases, cfg.state_domain)
    print(f"  [edmdc] pooled within-case pairs: Xk={Xk.shape} Uk={Uk.shape}")

    mean, U_r = _fit_pod(Xk, cfg.pod_rank)
    r = U_r.shape[1]
    Ak = _reduce(Xk, mean, U_r); Ak1 = _reduce(Xk1, mean, U_r)

    Gk = _poly_lift(Ak, cfg.poly_degree, cfg.poly_include_bias)
    Gk1 = _poly_lift(Ak1, cfg.poly_degree, cfg.poly_include_bias)
    n_obs = Gk.shape[1]
    print(f"  [edmdc] lift: r={r} -> n_obs={n_obs} (deg {cfg.poly_degree}, "
          f"bias={cfg.poly_include_bias})")

    reg = PKDMDc(svd_rank=cfg.dmdc_svd_rank)
    reg.fit(Gk, Uk, y=Gk1)
    A_op = np.asarray(reg.state_matrix_).real        # [n_obs, n_obs]
    B_op = np.asarray(reg.control_matrix_).real      # [n_obs, l]
    print(f"  [edmdc] A={A_op.shape} B={B_op.shape}")

    per_case_metrics: Dict[str, Dict] = {}
    extra_diag: Dict[str, float] = {}
    cond_B = float("nan"); lam_used = float("nan")
    for cid in cfg.cases:
        X, U, t_axis, n_train, n_valid = _case_arrays(data, cid, cfg.state_domain)
        a = _reduce(X, mean, U_r)
        G = _poly_lift(a, cfg.poly_degree, cfg.poly_include_bias)   # [T, n_obs]
        u_hat, cond_B, lam_used = _infer_control_lifted(A_op, B_op, G, cfg)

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
        bc.save_arrays(run_dir, f"edmdc_{cid}",
                       A=A_op, B=B_op, U_r=U_r, pod_mean=mean,
                       u_true=U_cmp, u_hat=u_hat, time=t_cmp,
                       cond_B=np.array([cond_B]), lam=np.array([lam_used]),
                       n_train=np.array([n_train]), n_valid=np.array([n_valid]))
        print(f"  [edmdc|{cid}] ctrlmax(full)={m['ctrlmax']:.4e} ({m['ctrlmax_label']})"
              f"  ctrlmax(test)={testwin:.4e}  condB={cond_B:.2e}  lam={lam_used:.2e}")

    extra = {"method_kind": "edmdc", "state_domain": cfg.state_domain,
             "fit_scope": "pooled_train", "pod_rank": r, "poly_degree": cfg.poly_degree,
             "n_obs": n_obs, "cond_B": cond_B, "lambda_used": lam_used,
             "control_capable": True, "pykoopman_version": getattr(pk, "__version__", "?")}
    extra.update(extra_diag)
    return per_case_metrics, extra


def main(cfg: EDMDcConfig = None):
    cfg = cfg or EDMDcConfig()
    if not _PK_OK:
        raise ImportError("pykoopman is required. `pip install pykoopman`. "
                          f"Original import error: {_PK_ERR}")
    method_name = f"edmdc_{cfg.state_domain}"

    def run_one(seed, run_dir):
        return run_edmdc(cfg, seed, run_dir)

    bc.run_seeded(method_name, run_one, seeds=cfg.seeds,
                  out_root=cfg.out_root or bc.RESULTS_ROOT)


if __name__ == "__main__":
    main(EDMDcConfig())
