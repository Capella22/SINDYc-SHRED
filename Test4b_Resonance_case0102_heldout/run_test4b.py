"""
SINDYc-SHRED  -  Test 4b: 0.63 Hz (near-resonant) forcing, case0102 HELD-OUT (Sources 2 + 3 = Load 04 + Load 16)
==============================================================================

Data     : ../Data/Resonance   (0.63 Hz (near-resonant) forced oscillation)
Training : case01 (Load 04), case02 (Load 16), case03 (Load 28)  - single source only
Evaluate : case0102 (Load 04 + Load 16) - never seen in training
           metrics on the last 15% of the trajectory (same window as Test 4)
           and on the full trajectory

Each training case is split in time: first 70% train, next 15% validation,
last 15% test. case0102 is NOT used for network training, early stopping,
MinMax scaling, latent normalisation or SINDYc identification.

The pipeline is run once for each seed in SEEDS. Terminal output, per seed
and as a summary over seeds:
  * RMSE of the inferred inputs u(t) (Load 04, Load 16, Load 28, G 01, G 09)
  * RMSE of f [mHz] and V [p.u.] after the decoder

Saved in results/seed_<seed>/: log, metrics.json, checkpoint.pt,
active_inputs_true_vs_reconstructed.png, inputs_true_vs_reconstructed.csv.
Saved in results/: summary_seeds.txt, summary_seeds.csv.

Usage:
    python run_test4b.py

Requirements: numpy, scipy, scikit-learn, torch, pysindy (>= 2.0)
"""

# =============================================================================
# USER SETTINGS
# =============================================================================
# Folder with case01.csv, case02.csv, case03.csv, case0102.csv.
# Absolute path, or relative to this script's folder.
DATA_DIR = "../Data/Resonance"

# Where log, metrics and checkpoint are written (relative to this script's folder).
OUTPUT_DIR = "results"

# One full training + evaluation per seed; results in OUTPUT_DIR/seed_<seed>/
SEEDS = [32, 42, 52, 62]
# =============================================================================

TRAIN_CASES = ["case01", "case02", "case03"]        # case0102 excluded from training
EVAL_CASE = "case0102"
RUN_NAME = "Test 4b - 0.63 Hz (near-resonant), trained on case01-03 only, case0102 held-out"


import csv
import json
import sys
import warnings
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler
from scipy.signal import butter, filtfilt
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent


###############################################################################
# CONSTANTS
###############################################################################

CONTROL_LOAD_MAP = {
    "case01":   ["Load 04"],
    "case02":   ["Load 16"],
    "case03":   ["Load 28"],
    "case0102": ["Load 04", "Load 16"],
}

# 5-D control: 3 disturbance loads (channels 0-2) + 2 generators (channels 3-4)
LOAD_CHANNEL = {"Load 04": 0, "Load 16": 1, "Load 28": 2}
GENERATOR_NAMES = ["G 01", "G 09"]
GEN_CHANNEL = {"G 01": 3, "G 09": 4}
CHANNEL_NAMES = ["Load 04", "Load 16", "Load 28", "G 01", "G 09"]

MEAS_PATTERNS = {
    "frequency": "Electrical Frequency in Hz",
    "voltage_magnitude": "u1, Magnitude in p.u.",
}
MEAS_SHORT = {"frequency": "freq", "voltage_magnitude": "volt"}


@dataclass
class Config:
    data_dir: str = DATA_DIR
    measurement_types: List[str] = field(
        default_factory=lambda: ["frequency", "voltage_magnitude"])

    n_observed: int = 15                 # physical buses observed (x 2 measurement types)
    control_dim: int = 5
    t_disturbance: float = 10.0
    t_start: Optional[float] = 10.0
    t_end: Optional[float] = None

    latent_dim: int = 17
    lags: int = 10
    gru_hidden: int = 64
    gru_layers: int = 2
    decoder_hidden: List[int] = field(default_factory=lambda: [256, 256])
    dropout: float = 0.1
    epochs: int = 1000
    batch_size: int = 64
    lr: float = 1e-3
    patience: int = 80

    sindy_poly_order: int = 1
    sindy_regularization: float = 100.0
    sindy_refit_every: int = 50
    sindy_posthoc_threshold: float = 0.02

    lf_cutoff_hz: float = 5.0
    ctrl_inference_lambda: float = 10.0  # ridge weight in u = (B'B + lam I)^-1 B' r

    window_size: int = 50
    window_stride: int = 10

    train_fraction: float = 0.7
    valid_fraction: float = 0.15
    seed: int = 62                       # overwritten for each value in SEEDS
    device: str = "auto"

    fs: float = 100.0                    # set from data

    def resolve_device(self):
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


class TeeLogger:
    """Duplicate stdout to both console and a log file."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()
        sys.stdout = self.terminal


###############################################################################
# DATA
###############################################################################

def parse_case_csv(path, measurement_types, load_names):
    """Parse a 39-bus CSV (2 header rows) in a single pass.

    Returns time [T], bus data [T, 39*n_types] (types stacked in order),
    load active power [T, n_loads], generator active power [T, 2], names.
    """
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        entities = [s.strip().strip('"') for s in next(reader)]
        measures = [s.strip().strip('"') for s in next(reader)]

        bus_cols = {mt: [] for mt in measurement_types}
        bus_names = {mt: [] for mt in measurement_types}
        load_cols = {n: None for n in load_names}
        gen_cols = {n: None for n in GENERATOR_NAMES}
        for i, (ent, mea) in enumerate(zip(entities, measures)):
            for mt in measurement_types:
                if "Bus" in ent and MEAS_PATTERNS[mt] in mea:
                    bus_cols[mt].append(i)
                    bus_names[mt].append(ent)
            for n in load_names:
                if n in ent and "Total Active Power in MW" in mea:
                    load_cols[n] = i
            for n in GENERATOR_NAMES:
                if ent == n and "Positive-sequence, active power in MW" in mea:
                    gen_cols[n] = i

        missing = [n for n, c in load_cols.items() if c is None]
        if missing:
            raise ValueError(f"Load(s) {missing} not found in {path}")

        cols = [0] + [c for mt in measurement_types for c in bus_cols[mt]] \
                   + [load_cols[n] for n in load_names]
        gen_idx = [gen_cols[n] for n in GENERATOR_NAMES]
        rows = []
        for row in reader:
            if not row:
                continue
            vals = [float(row[c]) for c in cols]
            vals += [float(row[c]) if c is not None else 0.0 for c in gen_idx]
            rows.append(vals)

    data = np.asarray(rows)
    n_bus = sum(len(bus_cols[mt]) for mt in measurement_types)
    n_l = len(load_names)
    names = [f"{b} [{MEAS_SHORT[mt]}]" for mt in measurement_types for b in bus_names[mt]]
    return (data[:, 0], data[:, 1:1 + n_bus], data[:, 1 + n_bus:1 + n_bus + n_l],
            data[:, 1 + n_bus + n_l:], names)


def load_case(cfg, case_id):
    load_names = CONTROL_LOAD_MAP[case_id]
    path = Path(cfg.data_dir) / f"{case_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - check DATA_DIR at the top of the script")
    t_all, x_all, loads, gens, names = parse_case_csv(path, cfg.measurement_types, load_names)

    t0 = cfg.t_start if cfg.t_start is not None else t_all[0]
    t1 = cfg.t_end if cfg.t_end is not None else t_all[-1]
    m = (t_all >= t0) & (t_all <= t1)
    t, x, loads, gens = t_all[m], x_all[m].astype(np.float32), loads[m], gens[m]

    # Controls as relative deviation from steady state: (P - P_ss) / |P_ss|
    k = np.searchsorted(t, cfg.t_disturbance)
    ref = slice(0, k) if k > 10 else slice(0, 1)
    load_ss, gen_ss = loads[ref].mean(0), gens[ref].mean(0)
    load_n = (loads - load_ss) / (np.abs(load_ss) + 1e-8)
    gen_n = (gens - gen_ss) / (np.abs(gen_ss) + 1e-8)

    u = np.zeros((len(t), cfg.control_dim), dtype=np.float32)
    for j, n in enumerate(load_names):
        u[:, LOAD_CHANNEL[n]] = load_n[:, j]
    for j, n in enumerate(GENERATOR_NAMES):
        u[:, GEN_CHANNEL[n]] = gen_n[:, j]

    print(f"  {case_id}: loads={load_names}, T={len(t)}")
    return {"case_id": case_id, "time": t, "x": x, "u": u,
            "active": [LOAD_CHANNEL[n] for n in load_names], "names": names}


def lowpass(x, fs, cutoff):
    nyq = fs / 2.0
    if cutoff >= 0.95 * nyq:
        return x.copy()
    b, a = butter(4, cutoff / nyq, btype="low")
    return filtfilt(b, a, x, axis=0).astype(np.float32)


def sensor_locations(n_channels, n_types, n_observed):
    n_phys = n_channels // n_types
    base = np.unique(np.linspace(0, n_phys - 1, n_observed, dtype=int))
    return base, np.concatenate([base + k * n_phys for k in range(n_types)])


def build_windows(case, scaler, sensor_locs, cfg):
    """Sample i: sensors x[i:i+lags], target / control / time at index i+lags-1."""
    lags = cfg.lags
    xs = scaler.transform(case["x"]).astype(np.float32)
    ys = scaler.transform(case["x_smooth"]).astype(np.float32)
    n = len(xs) - lags
    idx = np.arange(n)[:, None] + np.arange(lags)[None, :]
    n_tr = int(n * cfg.train_fraction)
    n_va = int(n * cfg.valid_fraction)
    return {
        "X": xs[:, sensor_locs][idx],                 # [n, lags, p]
        "U": case["u"][lags - 1:lags - 1 + n],        # [n, control_dim]
        "Y": ys[lags - 1:lags - 1 + n],               # [n, M]  (filtered, scaled)
        "gt": case["x"][lags - 1:lags - 1 + n],       # [n, M]  (raw, for evaluation)
        "t": case["time"][lags - 1:lags - 1 + n],
        "n": n, "n_tr": n_tr, "n_va": n_va,
        "splits": {"train": slice(0, n_tr), "valid": slice(n_tr, n_tr + n_va),
                   "test": slice(n_tr + n_va, n), "full": slice(0, n)},
    }


def stack_split(wins, case_ids, part, device):
    X, U, Y, S = [], [], [], []
    for s, cid in enumerate(case_ids):
        w = wins[cid]
        sl = w["splits"][part]
        X.append(w["X"][sl]); U.append(w["U"][sl]); Y.append(w["Y"][sl])
        S.append(np.full(len(w["X"][sl]), s))
    np_d = {"X": np.concatenate(X), "U": np.concatenate(U),
            "Y": np.concatenate(Y), "seg": np.concatenate(S)}
    t_d = {k: torch.from_numpy(v).to(device) for k, v in np_d.items()}
    return np_d, t_d


###############################################################################
# MODEL
###############################################################################

def sindyc_library(z, u, poly_order=1):
    """Theta(z, u) = [1, z, u (, z_i z_j, u_k u_l)]."""
    cols = [torch.ones(z.shape[0], 1, device=z.device, dtype=z.dtype), z, u]
    if poly_order >= 2:
        i, j = torch.triu_indices(z.shape[1], z.shape[1], device=z.device)
        cols.append(z[:, i] * z[:, j])
        i, j = torch.triu_indices(u.shape[1], u.shape[1], device=z.device)
        cols.append(u[:, i] * u[:, j])
    if poly_order >= 3:
        raise NotImplementedError("poly_order > 2 not supported here")
    return torch.cat(cols, dim=1)


def library_size(n_z, n_u, poly_order):
    size = 1 + n_z + n_u
    if poly_order >= 2:
        size += n_z * (n_z + 1) // 2 + n_u * (n_u + 1) // 2
    return size


class SINDyCSHRED(nn.Module):
    """GRU encoder (sensors only) -> latent z -> MLP decoder (full state);
    SINDYc coefficients Xi map Theta(z, u) -> dz/dt (control enters only here)."""
    def __init__(self, n_sensors, state_dim, cfg):
        super().__init__()
        self.rnn = nn.GRU(n_sensors, cfg.gru_hidden, cfg.gru_layers, batch_first=True,
                          dropout=cfg.dropout if cfg.gru_layers > 1 else 0)
        self.rnn_to_latent = nn.Linear(cfg.gru_hidden, cfg.latent_dim)
        layers, in_dim = [], cfg.latent_dim
        for h in cfg.decoder_hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(cfg.dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, state_dim))
        self.decoder = nn.Sequential(*layers)
        lib_dim = library_size(cfg.latent_dim, cfg.control_dim, cfg.sindy_poly_order)
        self.sindy_coefficients = nn.Parameter(torch.randn(lib_dim, cfg.latent_dim) * 0.01)
        self.poly_order = cfg.sindy_poly_order

    def encode(self, x):
        out, _ = self.rnn(x)
        return self.rnn_to_latent(out[:, -1, :])

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))

    def sindy_dz(self, z, u):
        return sindyc_library(z, u, self.poly_order) @ self.sindy_coefficients

    @torch.no_grad()
    def ls_refit(self, z, dz, u):
        theta = sindyc_library(z, u, self.poly_order)
        self.sindy_coefficients.data.copy_(torch.linalg.lstsq(theta, dz).solution)


@torch.no_grad()
def encode_all(model, X, bs=2048):
    model.eval()
    return torch.cat([model.encode(X[i:i + bs]) for i in range(0, len(X), bs)])


@torch.no_grad()
def decode_all(model, Z, bs=2048):
    model.eval()
    return torch.cat([model.decode(Z[i:i + bs]) for i in range(0, len(Z), bs)])


def train_model(model, train, valid, cfg, device):
    print("\nTraining SINDYc-SHRED")
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)
    dt = 1.0 / cfg.fs
    pf, n_euler = 2, 5                    # predict 2 steps ahead with 5 Euler sub-steps
    dt_sub = dt * pf / n_euler
    X, U, Y, S = train["X"], train["U"], train["Y"], train["seg"]
    N, bs = len(X), cfg.batch_size

    best, best_state, wait = float("inf"), None, 0
    for ep in range(cfg.epochs):
        model.train()
        tl = sl = 0.0
        for i in range(0, N, bs):            # contiguous batches (no shuffle): needed for z_{i+pf}
            bx, bu, by, bsg = X[i:i + bs], U[i:i + bs], Y[i:i + bs], S[i:i + bs]
            z = model.encode(bx)
            l_rec = F.mse_loss(model.decode(z), by)
            l_sin = torch.zeros((), device=device)
            if len(z) >= pf + 2:
                same = bsg[1:-pf] == bsg[1 + pf:]          # never pair samples of different cases
                if same.any():
                    zp, u0 = z[1:-pf], bu[1:-pf]
                    for _ in range(n_euler):
                        zp = zp + dt_sub * model.sindy_dz(zp, u0)
                    l_sin = F.mse_loss(zp[same], z[1 + pf:][same])
            loss = l_rec + cfg.sindy_regularization * l_sin
            opt.zero_grad()
            if not torch.isfinite(loss):
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += l_rec.item() * len(bx)
            sl += l_sin.item() * len(bx)
        tl /= N; sl /= N

        # Periodic least-squares refit of Xi on the current latent (per-case finite differences)
        if (ep + 1) % cfg.sindy_refit_every == 0:
            z_all = encode_all(model, X)
            zs, dzs, us = [], [], []
            for s in torch.unique(S):
                m = S == s
                zc, uc = z_all[m], U[m]
                if len(zc) >= 3:
                    dzs.append((zc[2:] - zc[:-2]) / (2 * dt)); zs.append(zc[1:-1]); us.append(uc[1:-1])
            model.ls_refit(torch.cat(zs), torch.cat(dzs), torch.cat(us))

        model.eval()
        with torch.no_grad():
            vl = F.mse_loss(decode_all(model, encode_all(model, valid["X"])), valid["Y"]).item()
        sched.step(vl)
        if vl < best:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if (ep + 1) % 50 == 0 or ep == 0:
            print(f"  Epoch {ep + 1:4d}: train={tl:.6f} valid={vl:.6f} (best={best:.6f}) sindy={sl:.6f}")
        if wait >= cfg.patience:
            print(f"  Early stopping at epoch {ep + 1}")
            break

    model.load_state_dict(best_state)
    print(f"  Best validation loss: {best:.6f}")


###############################################################################
# SINDYc IDENTIFICATION, ROLLOUT, CONTROL INFERENCE
###############################################################################

def normalize_latent(z, zmin, zmax):
    return 2.0 * (z - zmin) / (zmax - zmin + 1e-10) - 1.0


def denormalize_latent(zn, zmin, zmax):
    return (zn + 1.0) / 2.0 * (zmax - zmin + 1e-10) + zmin


def make_rhs_factory(sindy):
    if sindy["linear"]:
        A, B, c = sindy["A"], sindy["B"], sindy["c"]
        return lambda ui: (lambda t, z: A @ z + B @ ui(t) + c)
    m = sindy["model"]
    return lambda ui: (lambda t, z: m.predict(z[None], u=np.atleast_2d(ui(t))).ravel())


def windowed_rollout(rhs_factory, z, u, dt, window=50, stride=10):
    """Cosine-blended overlapping short SINDYc rollouts, each started from the
    encoder latent."""
    T, d = z.shape
    result, weights = np.zeros((T, d)), np.zeros(T)
    hann = 0.5 * (1 - np.cos(2 * np.pi * np.arange(window) / max(window - 1, 1)))
    max_allowed = max(50.0, 10.0 * np.max(np.abs(z)))
    starts = list(range(0, max(1, T - window + 1), stride))
    n_ok = 0
    for s in starts:
        e = min(s + window, T)
        ns = e - s
        if ns < 2:
            continue
        tw = np.arange(ns) * dt
        ui = interp1d(tw, u[s:e], axis=0, kind="linear", fill_value="extrapolate")
        try:
            sol = solve_ivp(rhs_factory(ui), (0, tw[-1]), z[s], t_eval=tw, method="RK45",
                            rtol=1e-6, atol=1e-8, max_step=dt * 10)
        except Exception:
            continue
        if sol.status != 0 or sol.y.shape[1] < ns:
            continue
        sim = sol.y.T[:ns]
        if not np.all(np.isfinite(sim)) or np.any(np.abs(sim) > max_allowed):
            continue
        w = hann[:ns]
        result[s:e] += sim * w[:, None]
        weights[s:e] += w
        n_ok += 1
    mask = weights > 0
    result[mask] /= weights[mask, None]
    result[~mask] = z[~mask]
    if n_ok < len(starts):
        print(f"    windowed rollout: {n_ok}/{len(starts)} windows succeeded")
    return result


def _pack_sindy(m, cfg):
    Xi = m.coefficients()
    names = [n.strip() for n in m.get_feature_names()]
    d = cfg.latent_dim
    A, B, c = np.zeros((d, d)), np.zeros((d, cfg.control_dim)), np.zeros(d)
    for j, n in enumerate(names):
        if n == "1":
            c = Xi[:, j].copy()
        elif n.startswith("x") and n[1:].isdigit():
            A[:, int(n[1:])] = Xi[:, j]
        elif n.startswith("u") and n[1:].isdigit():
            B[:, int(n[1:])] = Xi[:, j]
    return {"model": m, "Xi": Xi, "names": names, "A": A, "B": B, "c": c,
            "linear": cfg.sindy_poly_order == 1}


def identify_sindyc(model, train_np, train_t, cfg):
    """Post-hoc PySINDy STLSQ fit on the frozen, normalised training latents
    (one trajectory per training case)."""
    import pysindy as ps
    dt = 1.0 / cfg.fs
    z = encode_all(model, train_t["X"]).cpu().numpy()
    zmin, zmax = z.min(0), z.max(0)
    zn = normalize_latent(z, zmin, zmax)
    segs = np.unique(train_np["seg"])
    z_tr = [zn[train_np["seg"] == s] for s in segs]
    u_tr = [train_np["U"][train_np["seg"] == s] for s in segs]

    def fit(threshold, alpha):
        m = ps.SINDy(optimizer=ps.STLSQ(threshold=threshold, alpha=alpha),
                     differentiation_method=ps.differentiation.SmoothedFiniteDifference(),
                     feature_library=ps.PolynomialLibrary(degree=cfg.sindy_poly_order))
        m.fit(z_tr, t=dt, u=u_tr)
        info = _pack_sindy(m, cfg)
        rhs = make_rhs_factory(info)
        errs = [np.mean((windowed_rollout(rhs, zt, ut, dt, cfg.window_size, cfg.window_stride)
                         - zt) ** 2) for zt, ut in zip(z_tr, u_tr)]
        info["mse"] = float(np.mean(errs))
        return info

    info = fit(cfg.sindy_posthoc_threshold, 0.7)
    print(f"  Post-hoc SINDYc: threshold={cfg.sindy_posthoc_threshold}, "
          f"{np.count_nonzero(info['Xi'])}/{info['Xi'].size} active terms, "
          f"windowed MSE={info['mse']:.4e}")
    if not np.isfinite(info["mse"]) or info["mse"] > 1.0:
        alt = fit(0.0, 1.0)
        print(f"  Unthresholded fit: windowed MSE={alt['mse']:.4e}")
        if alt["mse"] < info["mse"] or not np.isfinite(info["mse"]):
            info = alt
    info["zmin"], info["zmax"] = zmin, zmax
    return info


def infer_control(zn, sindy, dt, lam):
    """u_hat = (B'B + lam I)^-1 B' (dz/dt - A z - c)   (ridge inverse)."""
    dz = np.gradient(zn, dt, axis=0)
    resid = dz - zn @ sindy["A"].T - sindy["c"][None, :]
    B = sindy["B"]
    B_inv = np.linalg.solve(B.T @ B + lam * np.eye(B.shape[1]), B.T)
    return resid @ B_inv.T


###############################################################################
# EVALUATION
###############################################################################

@torch.no_grad()
def run_on_case(model, w, scaler, sindy, cfg, device):
    dt = 1.0 / cfg.fs
    X = torch.from_numpy(w["X"]).to(device)
    z = encode_all(model, X)
    recon = scaler.inverse_transform(decode_all(model, z).cpu().numpy())
    zn = normalize_latent(z.cpu().numpy(), sindy["zmin"], sindy["zmax"])
    z_roll = windowed_rollout(make_rhs_factory(sindy), zn, w["U"], dt,
                              cfg.window_size, cfg.window_stride)
    z_roll_raw = torch.tensor(denormalize_latent(z_roll, sindy["zmin"], sindy["zmax"]),
                              dtype=torch.float32, device=device)
    rollout = scaler.inverse_transform(decode_all(model, z_roll_raw).cpu().numpy())
    u_inf = infer_control(zn, sindy, dt, cfg.ctrl_inference_lambda)
    return {"t": w["t"], "gt": w["gt"], "recon": recon, "rollout": rollout,
            "u_true": w["U"], "u_inf": u_inf}


def window_metrics(r, sl, active, n_phys):
    gt = r["gt"][sl]
    f, v = slice(0, n_phys), slice(n_phys, 2 * n_phys)
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
    out = {"states_after_decoder": {
        "SHRED reconstruction": {"f_rmse_mHz": 1e3 * rmse(r["recon"][sl][:, f], gt[:, f]),
                                 "V_rmse_pu": rmse(r["recon"][sl][:, v], gt[:, v])},
        "decoded SINDYc rollout": {"f_rmse_mHz": 1e3 * rmse(r["rollout"][sl][:, f], gt[:, f]),
                                   "V_rmse_pu": rmse(r["rollout"][sl][:, v], gt[:, v])}}}
    ctrl = {}
    for k, name in enumerate(CHANNEL_NAMES):
        ut, ui = r["u_true"][sl, k], r["u_inf"][sl, k]
        corr = (float(np.corrcoef(ui, ut)[0, 1])
                if np.std(ut) > 1e-10 and np.std(ui) > 1e-10 else float("nan"))
        role = ("active load" if k in active else
                "generator" if k in GEN_CHANNEL.values() else "inactive load (true = 0)")
        ctrl[name] = {"role": role, "rmse": rmse(ui, ut), "corr": corr,
                      "rms_true": float(np.sqrt(np.mean(ut ** 2))),
                      "rms_inferred": float(np.sqrt(np.mean(ui ** 2)))}
    out["inputs"] = ctrl
    out["inputs_max_rmse"] = max(c["rmse"] for c in ctrl.values())
    return out


def print_report(m, title):
    print("\n" + "-" * 78)
    print(title)
    print("-" * 78)
    print("  Inputs u(t)  [relative deviation from steady state, (P - P_ss)/|P_ss|]")
    print(f"    {'channel':9s} {'role':26s} {'RMSE':>9s} {'corr':>7s} {'RMS true':>9s} {'RMS inf':>9s}")
    for name, c in m["inputs"].items():
        corr = "   --" if np.isnan(c["corr"]) else f"{c['corr']:7.3f}"
        print(f"    {name:9s} {c['role']:26s} {c['rmse']:9.4f} {corr:>7s} "
              f"{c['rms_true']:9.4f} {c['rms_inferred']:9.4f}")
    print(f"    max RMSE over the 5 inputs = {m['inputs_max_rmse']:.4f}")
    print("  States after the decoder (all 39 buses)")
    for name, s in m["states_after_decoder"].items():
        print(f"    {name:24s}  f RMSE = {s['f_rmse_mHz']:7.3f} mHz    V RMSE = {s['V_rmse_pu']:.3e} p.u.")


def plot_active_inputs(r, w, active, m_test, title, path):
    """True vs reconstructed u(t) for the active sources, whole trajectory
    (RMSE / corr in the titles are computed on the last 15%)."""
    t = r["t"]
    fig, axes = plt.subplots(len(active), 1, figsize=(12, 2.8 * len(active)), sharex=True,
                             squeeze=False)
    for ax, k in zip(axes[:, 0], active):
        name = CHANNEL_NAMES[k]
        c = m_test["inputs"][name]
        ax.plot(t, r["u_true"][:, k], "k", lw=1.0, label="true")
        ax.plot(t, r["u_inf"][:, k], color="tab:red", ls="--", lw=0.9, label="reconstructed (SINDYc)")
        ax.set_ylabel(name, fontsize=10)
        ax.set_title(f"{name}  -  test window: RMSE = {c['rmse']:.4f}, corr = {c['corr']:.3f}", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="upper right")
    axes[-1, 0].set_xlabel("Time [s]")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_inputs_csv(r, path):
    cols = ["time"] + [f"{n}_{s}" for n in CHANNEL_NAMES for s in ("true", "reconstructed")]
    data = np.column_stack([r["t"]] + [a for k in range(len(CHANNEL_NAMES))
                                       for a in (r["u_true"][:, k], r["u_inf"][:, k])])
    np.savetxt(path, data, delimiter=",", header=",".join(cols), comments="", fmt="%.6g")


def to_py(o):
    if isinstance(o, dict):
        return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


###############################################################################
# MAIN
###############################################################################

def run_seed(seed):
    """Full pipeline (data -> training -> SINDYc -> evaluation) for one seed.
    Everything is saved in OUTPUT_DIR/seed_<seed>/."""
    cfg = Config()
    cfg.seed = seed
    cfg.data_dir = str((BASE_DIR / DATA_DIR).resolve())
    out = BASE_DIR / OUTPUT_DIR / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    tee = TeeLogger(out / f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    sys.stdout = tee
    try:
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        device = cfg.resolve_device()
        held_out = EVAL_CASE not in TRAIN_CASES
        print(f"Run: {RUN_NAME}   device: {device}   seed: {cfg.seed}")
        print(f"Data folder    : {cfg.data_dir}")
        print(f"Training cases : {TRAIN_CASES}")
        print(f"Evaluated case : {EVAL_CASE} ({'held-out, never seen in training' if held_out else 'seen in training'})")

        all_ids = list(dict.fromkeys(TRAIN_CASES + [EVAL_CASE]))
        print("\nLoading data")
        cases = {cid: load_case(cfg, cid) for cid in all_ids}
        T = min(len(c["time"]) for c in cases.values())
        for c in cases.values():
            c["time"], c["x"], c["u"] = c["time"][:T], c["x"][:T], c["u"][:T]
        t0 = cases[TRAIN_CASES[0]]["time"]
        cfg.fs = float(1.0 / (t0[1] - t0[0]))
        M = cases[TRAIN_CASES[0]]["x"].shape[1]
        n_types = len(cfg.measurement_types)
        n_phys = M // n_types
        base_locs, sensor_locs = sensor_locations(M, n_types, cfg.n_observed)
        print(f"  T={T} per case, M={M} channels, fs={cfg.fs:.1f} Hz")
        print(f"  Observed buses ({len(base_locs)}): {[b + 1 for b in base_locs.tolist()]} "
              f"x {n_types} types = {len(sensor_locs)} sensor channels")

        for c in cases.values():
            c["x_smooth"] = lowpass(c["x"], cfg.fs, cfg.lf_cutoff_hz)
        scaler = MinMaxScaler().fit(np.vstack([cases[cid]["x_smooth"] for cid in TRAIN_CASES]))
        wins = {cid: build_windows(cases[cid], scaler, sensor_locs, cfg) for cid in all_ids}

        train_np, train_t = stack_split(wins, TRAIN_CASES, "train", device)
        _, valid_t = stack_split(wins, TRAIN_CASES, "valid", device)
        print(f"  Samples: train={len(train_np['X'])}, valid={len(valid_t['X'])}")

        model = SINDyCSHRED(len(sensor_locs), M, cfg).to(device)
        train_model(model, train_t, valid_t, cfg, device)

        print("\nPost-hoc SINDYc identification (training latents only)")
        sindy = identify_sindyc(model, train_np, train_t, cfg)

        print("\nEvaluating on", EVAL_CASE)
        w = wins[EVAL_CASE]
        r = run_on_case(model, w, scaler, sindy, cfg, device)
        active = cases[EVAL_CASE]["active"]
        metrics = {"run": RUN_NAME, "train_cases": TRAIN_CASES, "eval_case": EVAL_CASE,
                   "held_out": held_out, "data_dir": cfg.data_dir, "config": asdict(cfg),
                   "windows": {"last15": window_metrics(r, w["splits"]["test"], active, n_phys)}}
        if held_out:
            metrics["windows"]["full"] = window_metrics(r, w["splits"]["full"], active, n_phys)

        print("\n" + "=" * 78)
        print(f"RESULTS - {RUN_NAME}")
        print("=" * 78)
        print_report(metrics["windows"]["last15"], f"{EVAL_CASE} - last 15% of the trajectory (test window)")
        if held_out:
            print_report(metrics["windows"]["full"], f"{EVAL_CASE} - full trajectory")

        with open(out / "metrics.json", "w") as f:
            json.dump(to_py(metrics), f, indent=2)
        torch.save({"model": model.state_dict(), "config": asdict(cfg),
                    "train_cases": TRAIN_CASES, "sensor_locs": sensor_locs,
                    "scaler_min": scaler.min_, "scaler_scale": scaler.scale_,
                    "A": sindy["A"], "B": sindy["B"], "c": sindy["c"],
                    "zmin": sindy["zmin"], "zmax": sindy["zmax"]}, out / "checkpoint.pt")
        plot_active_inputs(r, w, active, metrics["windows"]["last15"],
                           f"{RUN_NAME}\nActive input(s): true vs reconstructed - seed {seed}",
                           out / "active_inputs_true_vs_reconstructed.png")
        save_inputs_csv(r, out / "inputs_true_vs_reconstructed.csv")
        print(f"\nSaved to {out}")
        return metrics
    finally:
        tee.close()


def print_seed_summary(all_metrics):
    """Table over seeds of the last-15% metrics, plus mean and std."""
    rows = []
    for seed, m in all_metrics.items():
        w = m["windows"]["last15"]
        s = w["states_after_decoder"]["SHRED reconstruction"]
        rows.append([seed] + [w["inputs"][n]["rmse"] for n in CHANNEL_NAMES]
                    + [w["inputs_max_rmse"], s["f_rmse_mHz"], s["V_rmse_pu"]])
    a = np.array(rows, dtype=float)
    head = (f"{'seed':>6s}" + "".join(f"{n:>9s}" for n in CHANNEL_NAMES)
            + f"{'max':>9s}{'f [mHz]':>9s}{'V [p.u.]':>11s}")
    lines = ["=" * len(head), f"SUMMARY OVER SEEDS - {RUN_NAME}",
             f"{EVAL_CASE}, last 15% of the trajectory",
             "Input RMSE per channel, max input RMSE, f / V RMSE after the decoder (SHRED reconstruction)",
             "=" * len(head), head]
    fmt = lambda v: "".join(f"{x:9.4f}" for x in v[:6]) + f"{v[6]:9.3f}{v[7]:11.3e}"
    for r in a:
        lines.append(f"{int(r[0]):6d}" + fmt(r[1:]))
    lines.append("-" * len(head))
    lines.append(f"{'mean':>6s}" + fmt(a[:, 1:].mean(0)))
    lines.append(f"{'std':>6s}" + fmt(a[:, 1:].std(0)))
    text = "\n".join(lines)
    print("\n" + text)
    out = BASE_DIR / OUTPUT_DIR
    (out / "summary_seeds.txt").write_text(text + "\n", encoding="utf-8")
    cols = ["seed"] + [f"rmse_{n}" for n in CHANNEL_NAMES] + ["rmse_max_input", "f_rmse_mHz", "V_rmse_pu"]
    np.savetxt(out / "summary_seeds.csv", a, delimiter=",", header=",".join(cols),
               comments="", fmt="%.6g")
    print(f"\nSummary saved to {out / 'summary_seeds.txt'}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    all_metrics = {}
    for seed in SEEDS:
        print("\n" + "#" * 78 + f"\n# SEED {seed}\n" + "#" * 78)
        all_metrics[seed] = run_seed(seed)
    print_seed_summary(all_metrics)


if __name__ == "__main__":
    main()
