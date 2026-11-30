"""
SINDYc-SHRED Pipeline for Power Grid Oscillation Reconstruction
=================================================================

Extends the SINDy-SHRED framework with SINDy-with-Control (SINDYc):
  - LF pathway: GRU encoder (sensors only) -> latent z(t)
                 + SINDYc regularization: dz/dt = Xi^T * Theta(z, u)
                 + MLP decoder -> full 39-bus state reconstruction
  - HF pathway: Hierarchical temporal-frequency peeling layers (gated, off by default)

Control input u(t) is a 5-D exogenous signal: 3 disturbance load channels
(Load 04, Load 16, Load 28) + 2 generator active power channels (G 01, G 09).
It enters the SINDYc library but NOT the encoder. This enables:
  - Learning how control affects latent dynamics
  - Forecasting with known future control trajectories
  - Cross-case generalization (train on one disturbance, test on another)

Data: IEEE 39-bus system frequency measurements + 5-D control input.

Usage:
    python main_pipeline_sindyc.py --case case01 --test-case case02
"""

import json
import math
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from scipy.signal import butter, filtfilt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import pandas as pd
import sys

import platform
import time

warnings.filterwarnings('ignore')


class TeeLogger:
    """Duplicate stdout to both console and a log file."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w")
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
# COMPUTATIONAL INFRASTRUCTURE & TIMING UTILITIES
###############################################################################

class TimingLogger:
    """Track wall-clock timing for pipeline steps."""

    def __init__(self):
        self.timings = OrderedDict()
        self.start_times = {}
        self.total_start = None

    def start_total(self):
        self.total_start = time.time()

    def start(self, step_name):
        self.start_times[step_name] = time.time()

    def stop(self, step_name):
        if step_name in self.start_times:
            duration = time.time() - self.start_times[step_name]
            self.timings[step_name] = duration
            return duration
        return 0

    def get_total(self):
        if self.total_start:
            return time.time() - self.total_start
        return 0

    def format_duration(self, duration):
        if duration < 60:
            return f"{duration:.2f} sec"
        elif duration < 3600:
            return f"{int(duration // 60)}m {duration % 60:.2f}s"
        else:
            h = int(duration // 3600)
            m = int((duration % 3600) // 60)
            s = duration % 60
            return f"{h}h {m}m {s:.2f}s"

    def print_summary(self):
        print("\n" + "="*70)
        print("TIMING SUMMARY")
        print("="*70)
        for step, duration in self.timings.items():
            print(f"  {step:<50} {self.format_duration(duration):>15}")
        print("-"*70)
        print(f"  {'TOTAL':<50} {self.format_duration(self.get_total()):>15}")
        print("="*70)

    def to_dict(self):
        result = dict(self.timings)
        result['TOTAL'] = self.get_total()
        return result


def print_computing_infrastructure(output_dir):
    """Print and save computing infrastructure details."""
    import os

    info = OrderedDict()
    info["os"] = platform.platform()
    info["processor"] = platform.processor()
    info["cpu_count"] = os.cpu_count()
    info["python"] = sys.version.split()[0]
    info["pytorch"] = torch.__version__
    info["cuda_available"] = torch.cuda.is_available()

    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_memory_gb"] = f"{props.total_memory / 1e9:.1f}"
        info["cuda_version"] = torch.version.cuda
    else:
        info["gpu_name"] = "N/A (CPU only)"
        info["gpu_memory_gb"] = "N/A"
        info["cuda_version"] = "N/A"

    for lib_name, lib in [("numpy", np), ("scipy", None),
                          ("sklearn", None), ("pandas", pd),
                          ("matplotlib", matplotlib), ("pysindy", None)]:
        try:
            if lib is None:
                lib = __import__(lib_name)
            info[f"{lib_name}_version"] = lib.__version__
        except (ImportError, AttributeError):
            info[f"{lib_name}_version"] = "not found"

    print("\n" + "="*70)
    print("COMPUTING INFRASTRUCTURE")
    print("="*70)
    for k, v in info.items():
        print(f"  {k:<25} {v}")
    print("="*70)

    with open(Path(output_dir) / "infrastructure.json", "w") as f:
        json.dump(info, f, indent=2, default=str)

    return info


def count_parameters_breakdown(model):
    """Count model parameters with per-component breakdown."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    breakdown = OrderedDict()
    for name, child in model.named_children():
        child_params = sum(p.numel() for p in child.parameters())
        if child_params > 0:
            breakdown[name] = child_params
    # Catch any direct parameters not in children (e.g. sindy_coefficients)
    child_total = sum(breakdown.values())
    if child_total < total:
        breakdown["(direct parameters)"] = total - child_total

    print("\n" + "="*70)
    print("PARAMETER SUMMARY")
    print("="*70)
    for comp, count in breakdown.items():
        print(f"  {comp:<40} {count:>10,}")
    print("-"*70)
    print(f"  {'Total':<40} {total:>10,}")
    print(f"  {'Trainable':<40} {trainable:>10,}")
    if total - trainable > 0:
        print(f"  {'Frozen':<40} {total - trainable:>10,}")
    print("="*70)

    return {"total": total, "trainable": trainable,
            "breakdown": breakdown}

###############################################################################
# CONFIGURATION
###############################################################################

# Mapping from case ID to the load bus(es) that act as control input
CONTROL_LOAD_MAP = {
    "case01":   ["Load 04"],
    "case02":   ["Load 16"],
    "case03":   ["Load 28"],
    "case0102": ["Load 04", "Load 16"],
}

# Only the three disturbance loads used across cases (channels 0–2)
CONTROL_CHANNEL_MAP = {
    "Load 04": 0,
    "Load 16": 1,
    "Load 28": 2,
}

# For figure 12: active load and its corresponding bus, per case
_CASE_LOAD_BUS = {
    "case01":   ("Load 04", "Bus 04"),
    "case02":   ("Load 16", "Bus 16"),
    "case03":   ("Load 28", "Bus 28"),
    "case0102": ("Load 04", "Bus 04"),
}

# Generators G 01 and G 09: active power channels 3–4
ALL_GENERATOR_NAMES = ["G 01", "G 09"]

GENERATOR_CHANNEL_MAP = {
    "G 01": 3,
    "G 09": 4,
}

@dataclass
class PipelineConfig:
    """Full configuration for the SINDYc-SHRED pipeline."""
    # Data
    data_dir: str = "data"
    output_dir: str = "results"
    case_ids: List[str] = field(default_factory=lambda: ["case01", "case02", "case03", "case0102"])
    measurement_type: List[str] = field(default_factory=lambda: ["frequency"])  # any combination of "frequency", "voltage_magnitude", "angle"

    # Observation setup
    n_observed: int = 5                 # number of observed PMU sensors (default: all 39)

    # Control — 5D: 3 disturbance load channels (Load 04/16/28) + 2 generator active power channels (G 01, G 09)
    control_dim: int = 5
    control_normalize: str = "deviation" # "deviation" (from steady-state) or "raw"

    # Time windowing
    t_disturbance: float = 10.0          # time when disturbance starts (seconds)
    t_start: Optional[float] = None      # start time for data (None = use all)
    t_end: Optional[float] = None        # end time for data (None = use all)

    # ---------- LF pathway ----------
    lf_mode: str = "sindyc_shred"        # "sindyc_shred" or "vanilla_shred"
    latent_dim: int = 30
    lags: int = 10
    lstm_hidden: int = 64
    lstm_layers: int = 2
    decoder_hidden: List[int] = field(default_factory=lambda: [256, 256])
    dropout: float = 0.1
    lf_epochs: int = 1000
    lf_batch_size: int = 64
    lf_lr: float = 1e-3
    lf_patience: int = 80

    # SINDYc specific
    sindy_poly_order: int = 1
    sindy_include_sine: bool = False
    sindy_include_cross_terms: bool = False  # pure linear library: [1, z, u]
    sindy_regularization: float = 100.0     # high weight — SINDy shapes latent from epoch 1
    sindy_threshold: float = 0.0             # no sparsification during training
    sindy_thres_epoch: int = 50              # cleanup every 50 epochs (threshold=0 only prunes exact zeros)
    sindy_warmup_epochs: int = 0             # no warmup — SINDy active from epoch 1
    sindy_posthoc_threshold: float = 0.02     # post-hoc STLSQ threshold for sparsification

    # LF target smoothing
    lf_cutoff_hz: float = 5.0

    # ---------- HF pathway (gated) ----------
    enable_hf: bool = False              # OFF by default for this experiment
    t_hf: int = 20
    hf_conv_channels: List[int] = field(default_factory=lambda: [32, 64])
    hf_conv_kernel: int = 5
    hf_mlp_hidden: List[int] = field(default_factory=lambda: [128, 128])
    n_peel_layers: int = 2
    hf_epochs: int = 400
    hf_batch_size: int = 32
    hf_lr: float = 1e-4
    hf_patience: int = 30
    hf_warmup_epochs: int = 80
    lambda_sparse: float = 0.1
    lambda_sparse_finetune: float = 0.002
    finetune_epochs: int = 150
    max_freq_hz: float = 5.0
    lambda_mag: float = 0.001
    mag_threshold: float = 0.01

    # General
    seed: int = 42 #62
    device: str = "auto"
    train_fraction: float = 0.7
    valid_fraction: float = 0.15
    noise_std: float = 0.0  # eval-time Gaussian noise std on scaled observed sensor windows (0 = clean)

    # Set dynamically after loading data
    fs: float = 100.0                    # 39-bus data is 100 Hz (dt=0.01s)
    n_pmu_total: int = 39
    n_pmu_observed: int = 12

    # Forecasting
    forecast_seconds: float = 5.0        # how far to forecast beyond test window

    # Windowed SINDYc rollout
    sindy_window_size: int = 50          # steps per rollout window
    sindy_window_stride: int = 10        # stride between windows

    def resolve_device(self):
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


###############################################################################
# DATASETS
###############################################################################

class PMUTimeSeriesDataset(Dataset):
    """LF pathway dataset.
    Input X: [lags, n_sensors]       — observed sensor sequences
    Input U: [lags, control_dim]     — control values over the lag window (3D: one per load)
    Output Y: [n_pmu_total]          — full state target
    """
    def __init__(self, sensor_sequences, control_sequences, full_states):
        self.X = torch.tensor(sensor_sequences, dtype=torch.float32)
        self.U = torch.tensor(control_sequences, dtype=torch.float32)
        self.Y = torch.tensor(full_states, dtype=torch.float32)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.U[idx], self.Y[idx]


class HFWindowDataset(Dataset):
    """HF pathway dataset. Input: [T_hf, p], Output: [T_hf, M]."""
    def __init__(self, sensor_windows, full_windows):
        self.X = torch.tensor(sensor_windows, dtype=torch.float32)
        self.Y = torch.tensor(full_windows, dtype=torch.float32)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.Y[idx]


###############################################################################
# SINDYc LIBRARY
###############################################################################

def sindyc_library(z, u, poly_order, include_sine=False, include_cross_terms=True):
    """Build the SINDYc feature library Theta(z, u).

    The library contains functions of state z AND control u, but we only
    write ODEs for z (not for u). Control terms enable the discovered
    dynamics to depend on the exogenous input.

    Args:
        z: [B, latent_dim] tensor of latent states
        u: [B, control_dim] tensor of control inputs
        poly_order: max polynomial order
        include_sine: whether to append sin(z) columns
        include_cross_terms: whether to include z*u cross terms

    Returns:
        Theta: [B, library_dim] feature matrix
    """
    B, n_z = z.shape
    if u.dim() == 1:
        u = u.unsqueeze(1)
    n_u = u.shape[1]

    columns = [torch.ones(B, 1, device=z.device)]  # constant term

    # Order 1: state variables
    if poly_order >= 1:
        columns.append(z)                           # z_1, ..., z_dz
        columns.append(u)                           # u_1, ..., u_du

    # Order 2: state-state, state-control, control-control
    if poly_order >= 2:
        # z_i * z_j (upper triangular)
        for i in range(n_z):
            for j in range(i, n_z):
                columns.append((z[:, i] * z[:, j]).unsqueeze(1))
        # z_i * u_k (cross terms)
        if include_cross_terms:
            for i in range(n_z):
                for k in range(n_u):
                    columns.append((z[:, i] * u[:, k]).unsqueeze(1))
        # u_k * u_l (upper triangular)
        for k in range(n_u):
            for l in range(k, n_u):
                columns.append((u[:, k] * u[:, l]).unsqueeze(1))

    # Order 3: state-state-state only (control cross terms get very large)
    if poly_order >= 3:
        for i in range(n_z):
            for j in range(i, n_z):
                for k in range(j, n_z):
                    columns.append((z[:, i] * z[:, j] * z[:, k]).unsqueeze(1))

    # Cross terms for order 1 (z * u) when poly_order == 1
    # These are linear-in-z-and-u cross terms, important for control-affine systems
    if poly_order == 1 and include_cross_terms:
        for i in range(n_z):
            for k in range(n_u):
                columns.append((z[:, i] * u[:, k]).unsqueeze(1))

    if include_sine:
        columns.append(torch.sin(z))

    return torch.cat(columns, dim=1)


def sindyc_library_size(latent_dim, control_dim, poly_order,
                        include_sine=False, include_cross_terms=True):
    """Compute the number of columns in the SINDYc library."""
    n_z = latent_dim
    n_u = control_dim
    size = 1  # constant

    if poly_order >= 1:
        size += n_z + n_u

    if poly_order >= 2:
        size += n_z * (n_z + 1) // 2           # z_i * z_j
        if include_cross_terms:
            size += n_z * n_u                   # z_i * u_k
        size += n_u * (n_u + 1) // 2           # u_k * u_l

    if poly_order >= 3:
        size += n_z * (n_z + 1) * (n_z + 2) // 6

    # Cross terms at order 1
    if poly_order == 1 and include_cross_terms:
        size += n_z * n_u

    if include_sine:
        size += n_z

    return size


def sindyc_library_names(latent_dim, control_dim, poly_order,
                         include_sine=False, include_cross_terms=True):
    """Return human-readable names for each library column."""
    n_z, n_u = latent_dim, control_dim
    z_names = [f"z{i}" for i in range(n_z)]
    u_names = [f"u{k}" for k in range(n_u)]
    names = ["1"]

    if poly_order >= 1:
        names.extend(z_names)
        names.extend(u_names)

    if poly_order >= 2:
        for i in range(n_z):
            for j in range(i, n_z):
                names.append(f"{z_names[i]}*{z_names[j]}")
        if include_cross_terms:
            for i in range(n_z):
                for k in range(n_u):
                    names.append(f"{z_names[i]}*{u_names[k]}")
        for k in range(n_u):
            for l in range(k, n_u):
                names.append(f"{u_names[k]}*{u_names[l]}")

    if poly_order >= 3:
        for i in range(n_z):
            for j in range(i, n_z):
                for k in range(j, n_z):
                    names.append(f"{z_names[i]}*{z_names[j]}*{z_names[k]}")

    if poly_order == 1 and include_cross_terms:
        for i in range(n_z):
            for k in range(n_u):
                names.append(f"{z_names[i]}*{u_names[k]}")

    if include_sine:
        for i in range(n_z):
            names.append(f"sin({z_names[i]})")

    return names


###############################################################################
# For backward compatibility: autonomous SINDy library (used by vanilla mode)
###############################################################################

def sindy_library(z, poly_order, include_sine=False):
    """Build autonomous SINDy library Theta(z) (no control)."""
    B, n = z.shape
    columns = [torch.ones(B, 1, device=z.device)]
    if poly_order >= 1:
        columns.append(z)
    if poly_order >= 2:
        for i in range(n):
            for j in range(i, n):
                columns.append((z[:, i] * z[:, j]).unsqueeze(1))
    if poly_order >= 3:
        for i in range(n):
            for j in range(i, n):
                for k in range(j, n):
                    columns.append((z[:, i] * z[:, j] * z[:, k]).unsqueeze(1))
    if include_sine:
        columns.append(torch.sin(z))
    return torch.cat(columns, dim=1)


def sindy_library_size(latent_dim, poly_order, include_sine=False):
    n = latent_dim
    size = 1
    if poly_order >= 1: size += n
    if poly_order >= 2: size += n * (n + 1) // 2
    if poly_order >= 3: size += n * (n + 1) * (n + 2) // 6
    if include_sine: size += n
    return size


###############################################################################
# LF PATHWAY: SHREDNet with SINDYc
###############################################################################

class SHREDNet(nn.Module):
    """
    Recurrent encoder (sensors only) -> latent -> MLP decoder -> full state.

    When mode='sindyc_shred':
        - GRU encoder processes ONLY sensor observations
        - SINDYc coefficient matrix maps Theta(z, u) -> dz/dt
        - Control u enters at SINDy level, NOT encoder level
    When mode='vanilla_shred':
        - LSTM encoder + MLP decoder, no SINDy
    """
    def __init__(self, n_sensors, state_dim, latent_dim,
                 control_dim=1,
                 hidden_size=64, n_layers=2,
                 decoder_hidden=(256, 256), dropout=0.1,
                 mode="sindyc_shred",
                 sindy_poly_order=1, sindy_include_sine=False,
                 sindy_include_cross_terms=True):
        super().__init__()
        self.n_sensors = n_sensors
        self.state_dim = state_dim
        self.latent_dim = latent_dim
        self.control_dim = control_dim
        self.mode = mode

        # ---------- Encoder (sensors only — control does NOT enter here) ----------
        if mode == "sindyc_shred":
            self.rnn = nn.GRU(n_sensors, hidden_size, n_layers,
                              batch_first=True,
                              dropout=dropout if n_layers > 1 else 0)
        else:
            self.rnn = nn.LSTM(n_sensors, hidden_size, n_layers,
                               batch_first=True,
                               dropout=dropout if n_layers > 1 else 0)
        self.rnn_to_latent = nn.Linear(hidden_size, latent_dim)

        # ---------- Decoder (latent -> full state, no control) ----------
        layers = []
        in_dim = latent_dim
        for h in decoder_hidden:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = h
        layers.append(nn.Linear(in_dim, state_dim))
        self.decoder = nn.Sequential(*layers)

        # ---------- SINDYc coefficient matrix ----------
        if mode == "sindyc_shred":
            lib_dim = sindyc_library_size(latent_dim, control_dim,
                                          sindy_poly_order, sindy_include_sine,
                                          sindy_include_cross_terms)
            # Xi: [library_dim, latent_dim] — maps library features to dz/dt
            self.sindy_coefficients = nn.Parameter(
                torch.randn(lib_dim, latent_dim) * 0.01
            )
            self.sindy_poly_order = sindy_poly_order
            self.sindy_include_sine = sindy_include_sine
            self.sindy_include_cross_terms = sindy_include_cross_terms
            # Mask for thresholding (1 = active, 0 = pruned)
            self.register_buffer('sindy_mask', torch.ones(lib_dim, latent_dim))

    def encode(self, x):
        """Encode sensor-only sequence -> latent vector (last time step).
        Args:
            x: [B, lags, n_sensors] — observed sensor data (no control)
        """
        out, _ = self.rnn(x)
        return self.rnn_to_latent(out[:, -1, :])

    def encode_sequence(self, x):
        """Encode sensor sequence -> latent trajectory at every time step.
        Returns: [B, T, latent_dim]
        """
        out, _ = self.rnn(x)
        return self.rnn_to_latent(out)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        """Standard forward: encode sensors -> decode to full state."""
        return self.decode(self.encode(x))

    def get_latent(self, x):
        self.eval()
        with torch.no_grad():
            return self.encode(x).cpu().numpy()

    # ---------- SINDYc helpers ----------

    def sindy_predict_dz(self, z, u):
        """Predict dz/dt = Theta(z, u) @ (Xi * mask).

        Args:
            z: [B, latent_dim]
            u: [B, control_dim] or [B]
        """
        Theta = sindyc_library(z, u, self.sindy_poly_order,
                               self.sindy_include_sine,
                               self.sindy_include_cross_terms)
        Xi_masked = self.sindy_coefficients * self.sindy_mask
        return Theta @ Xi_masked

    def apply_sindy_threshold(self, threshold):
        """STLS step: threshold small coefficients."""
        with torch.no_grad():
            new_mask = (self.sindy_coefficients.abs() >= threshold).float()
            self.sindy_mask.copy_(new_mask)
            self.sindy_coefficients.data.mul_(new_mask)

    def stls_refit(self, z_all, dz_dt_all, u_all):
        """Least-squares refit of active SINDYc coefficients on training data.

        Args:
            z_all:     [N, latent_dim]  latent states
            dz_dt_all: [N, latent_dim]  time derivatives
            u_all:     [N, control_dim] control inputs at same time steps
        """
        with torch.no_grad():
            Theta = sindyc_library(z_all, u_all, self.sindy_poly_order,
                                   self.sindy_include_sine,
                                   self.sindy_include_cross_terms)
            lib_dim, latent_dim = self.sindy_coefficients.shape

            for j in range(latent_dim):
                active_j = self.sindy_mask[:, j].bool()
                n_active = active_j.sum().item()
                if n_active == 0:
                    continue
                Theta_active = Theta[:, active_j]
                target_j = dz_dt_all[:, j]
                sol = torch.linalg.lstsq(Theta_active, target_j.unsqueeze(1))
                xi_fit = sol.solution.squeeze(1)
                self.sindy_coefficients.data[:, j].zero_()
                self.sindy_coefficients.data[active_j, j] = xi_fit


###############################################################################
# HF PATHWAY: Temporal Peeling Layer (unchanged from reference)
###############################################################################

class HFPeelLayer(nn.Module):
    """Single HF layer: 1D Conv temporal encoder + per-timestep MLP decoder."""
    def __init__(self, n_observed, n_total, t_hf,
                 conv_channels=(32, 64), conv_kernel=5,
                 mlp_hidden=(128, 128), dropout=0.1, init_scale=0.1):
        super().__init__()
        conv_layers = []
        in_ch = n_observed
        for out_ch in conv_channels:
            pad = (conv_kernel - 1) // 2
            conv_layers.extend([
                nn.Conv1d(in_ch, out_ch, conv_kernel, padding=pad),
                nn.ReLU(), nn.Dropout(dropout)])
            in_ch = out_ch
        self.conv = nn.Sequential(*conv_layers)
        self.d_hidden = conv_channels[-1]

        mlp = []
        in_dim = self.d_hidden
        for h in mlp_hidden:
            mlp.extend([nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = h
        mlp.append(nn.Linear(in_dim, n_total))
        self.mlp = nn.Sequential(*mlp)

        self.gamma = nn.Parameter(torch.tensor(init_scale))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        B, T, D = h.shape
        out = self.mlp(h.reshape(B*T, D)).reshape(B, T, -1)
        return self.gamma * out


###############################################################################
# FULL MODEL
###############################################################################

class FullReconstructionModel(nn.Module):
    """LF + optional HF combined pipeline."""
    def __init__(self, lf_model, sensor_indices, n_total, t_hf,
                 n_peel_layers=0, hf_conv_channels=(32, 64),
                 hf_conv_kernel=5, hf_mlp_hidden=(128, 128), dropout=0.1):
        super().__init__()
        self.lf_model = lf_model
        self.register_buffer('sensor_indices',
                             torch.tensor(sensor_indices, dtype=torch.long))
        self.n_total = n_total
        self.n_observed = len(sensor_indices)
        self.t_hf = t_hf

        if n_peel_layers > 0:
            self.hf_layers = nn.ModuleList([
                HFPeelLayer(self.n_observed, n_total, t_hf,
                            conv_channels=list(hf_conv_channels),
                            conv_kernel=hf_conv_kernel,
                            mlp_hidden=list(hf_mlp_hidden),
                            dropout=dropout,
                            init_scale=0.1 / (i + 1))
                for i in range(n_peel_layers)
            ])
        else:
            self.hf_layers = nn.ModuleList()

    def forward_lf(self, sensor_history):
        return self.lf_model(sensor_history)

    def forward_hf(self, obs_residual_window, n_layers=None):
        """Apply HF layers sequentially to residual windows."""
        n = n_layers or len(self.hf_layers)
        if n == 0:
            B, T, _ = obs_residual_window.shape
            return torch.zeros(B, T, self.n_total, device=obs_residual_window.device), []
        corrections = []
        residual = obs_residual_window
        for i in range(n):
            c = self.hf_layers[i](residual)
            corrections.append(c)
            residual = obs_residual_window - sum(corrections)[:, :, self.sensor_indices]
        return sum(corrections), corrections


###############################################################################
# LOSS FUNCTIONS
###############################################################################

def temporal_freq_sparsity(signal, fs, max_freq_hz):
    """L1/L2 sparsity on in-band temporal FFT + out-of-band penalty."""
    fft = torch.fft.rfft(signal, dim=1)
    mag = torch.abs(fft)
    freqs = torch.fft.rfftfreq(signal.shape[1], d=1.0/fs, device=signal.device)
    in_band = (freqs <= max_freq_hz).float()
    out_band = 1.0 - in_band
    in_mag = mag * in_band[None, :, None]
    in_flat = in_mag.reshape(signal.shape[0], -1)
    l1 = in_flat.sum(-1)
    l2 = (in_flat**2).sum(-1).sqrt().clamp(min=1e-8)
    sparsity = (l1 / l2).mean()
    out_mag = mag * out_band[None, :, None]
    out_e = (out_mag.reshape(signal.shape[0], -1)**2).sum(-1)
    tot_e = (mag.reshape(signal.shape[0], -1)**2).sum(-1).clamp(min=1e-8)
    oob_penalty = (out_e / tot_e).mean()
    return sparsity + 100.0 * oob_penalty


def mag_penalty(correction, threshold):
    return F.relu(correction.abs().mean() - threshold) ** 2


###############################################################################
# WINDOWED SINDYc ROLLOUT WITH COSINE BLENDING
###############################################################################

def windowed_sindyc_rollout(sindy_model, z_latent, u_control, dt,
                            window_size=50, stride=10):
    """Cosine-blended overlapping SINDYc rollouts for stable ODE trajectories.

    Instead of one long (divergent) rollout, do many short overlapping rollouts,
    each re-initialized from the GRU encoder's latent state. Blend with cosine
    weights for smooth stitching.

    Args:
        sindy_model: fitted PySINDy model (with control support)
        z_latent: [T, latent_dim] normalized latent trajectory from GRU encoder
        u_control: [T] or [T, control_dim] control values aligned with z_latent
        dt: time step
        window_size: number of steps per rollout window
        stride: step distance between successive window starts

    Returns:
        result: [T, latent_dim] blended SINDYc rollout trajectory
    """
    from scipy.interpolate import interp1d

    T, d = z_latent.shape
    if u_control.ndim == 1:
        u_control = u_control[:, None]

    result = np.zeros((T, d))
    weights = np.zeros(T)

    # Cosine (Hann) window: zero at edges, max at center
    cos_win = 0.5 * (1 - np.cos(2 * np.pi * np.arange(window_size) / max(window_size - 1, 1)))

    starts = list(range(0, max(1, T - window_size + 1), stride))
    n_success = 0

    for start in starts:
        end = min(start + window_size, T)
        ns = end - start
        if ns < 2:
            continue
        t_win = np.arange(ns) * dt

        # Control for this window
        u_win = u_control[start:end]
        u_interp = interp1d(t_win, u_win, axis=0, kind='linear',
                            fill_value='extrapolate')

        z0 = z_latent[start]

        try:
            from scipy.integrate import solve_ivp

            def rhs(t, z):
                u_t = u_interp(t).reshape(1, -1)
                return sindy_model.predict(z.reshape(1, -1), u=u_t).flatten()

            sol = solve_ivp(rhs, (0, t_win[-1]), z0,
                            t_eval=t_win, method='RK45',
                            rtol=1e-6, atol=1e-8,
                            max_step=dt * 10)

            if sol.status == 0 and sol.y.shape[1] >= ns:
                sim = sol.y.T[:ns]
                # Check for divergence: allow larger range since latent
                # may legitimately reach values beyond [-1,1] during transients
                max_allowed = max(50.0, 10.0 * np.max(np.abs(z_latent)))
                if np.any(np.abs(sim) > max_allowed) or np.any(np.isnan(sim)):
                    continue
                w = cos_win[:ns]
                result[start:end] += sim * w[:, None]
                weights[start:end] += w
                n_success += 1
        except Exception:
            pass

    # Normalize by accumulated weights; fall back to encoder latent where no window covers
    mask = weights > 0
    result[mask] /= weights[mask, None]
    result[~mask] = z_latent[~mask]

    n_total_windows = len(starts)
    if n_success == 0:
        print(f"    WARNING: All {n_total_windows} windowed rollouts failed — "
              f"using encoder latent as fallback")
    elif n_success < n_total_windows:
        print(f"    Windowed rollout: {n_success}/{n_total_windows} windows succeeded")

    return result


def windowed_sindyc_rollout_autonomous(sindy_model, z_latent, dt,
                                       window_size=50, stride=10):
    """Windowed rollout for autonomous SINDy (no control).
    Used when control is not available (e.g., for comparison)."""
    T, d = z_latent.shape
    result = np.zeros((T, d))
    weights = np.zeros(T)
    cos_win = 0.5 * (1 - np.cos(2 * np.pi * np.arange(window_size) / max(window_size - 1, 1)))
    starts = list(range(0, max(1, T - window_size + 1), stride))

    for start in starts:
        end = min(start + window_size, T)
        ns = end - start
        t_win = np.arange(ns) * dt
        z0 = z_latent[start]
        try:
            from scipy.integrate import solve_ivp
            def rhs(t, z):
                return sindy_model.predict(z.reshape(1, -1)).flatten()
            sol = solve_ivp(rhs, (0, t_win[-1]), z0, t_eval=t_win, method='RK45',
                            rtol=1e-6, atol=1e-8, max_step=dt * 10)
            if sol.status == 0 and sol.y.shape[1] >= ns:
                sim = sol.y.T[:ns]
                if np.any(np.abs(sim) > 20) or np.any(np.isnan(sim)):
                    continue
                w = cos_win[:ns]
                result[start:end] += sim * w[:, None]
                weights[start:end] += w
        except Exception:
            pass
    mask = weights > 0
    result[mask] /= weights[mask, None]
    result[~mask] = z_latent[~mask]
    return result


###############################################################################
# DATA PREPARATION
###############################################################################

class DataPreparer:
    """Load 39-bus CSV data and prepare all datasets."""

    # Column name patterns for each measurement type
    MEASUREMENT_PATTERNS = {
        "frequency": "Electrical Frequency in Hz",
        "voltage_magnitude": "u1, Magnitude in p.u.",
        "angle": "U, rel.Angle in deg",
    }
    _SHORT_TYPE = {"frequency": "freq", "voltage_magnitude": "volt", "angle": "ang"}

    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self.scaler = None
        self.control_scaler = None

    def _parse_csv(self, csv_path, measurement_type, control_load_names):
        """Parse the 39-bus CSV with 2-header-row format.

        control_load_names: str or list[str] — one or more load names to extract.
        Always extracts generator active power columns for G 01 and G 09.
        Returns:
            time: [T] array
            bus_data: [T, 39] array of the selected measurement type
            control_data: [T, n_loads] array of control load active power
            gen_data: [T, 2] array of generator active power (G 01, G 09)
            bus_names: list of 39 bus names
        """
        import csv

        if isinstance(control_load_names, str):
            control_load_names = [control_load_names]

        with open(csv_path, 'r') as f:
            reader = csv.reader(f)
            header_entities = next(reader)   # Bus 01, Bus 01, Bus 01, ...
            header_measures = next(reader)   # Time in s, Magnitude, Frequency, Angle, ...

            # Identify columns
            meas_pattern = self.MEASUREMENT_PATTERNS[measurement_type]
            bus_cols = []
            bus_names = []
            ctrl_cols = {name: None for name in control_load_names}
            gen_cols = {name: None for name in ALL_GENERATOR_NAMES}
            time_col = 0

            for i, (entity, measure) in enumerate(zip(header_entities, header_measures)):
                # Clean quotes
                entity = entity.strip().strip('"')
                measure = measure.strip().strip('"')

                if 'Bus' in entity and meas_pattern in measure:
                    bus_cols.append(i)
                    bus_names.append(entity)

                for name in control_load_names:
                    if name in entity and 'Total Active Power in MW' in measure:
                        ctrl_cols[name] = i

                for name in ALL_GENERATOR_NAMES:
                    if entity == name and 'Positive-sequence, active power in MW' in measure:
                        gen_cols[name] = i

            for name, col in ctrl_cols.items():
                if col is None:
                    raise ValueError(f"Control load '{name}' active power "
                                     f"not found in {csv_path}")

            ctrl_col_list = [ctrl_cols[name] for name in control_load_names]
            gen_col_list = [gen_cols[name] for name in ALL_GENERATOR_NAMES]

            # Read data
            rows = []
            for row in reader:
                vals = [float(row[time_col])]
                vals += [float(row[c]) for c in bus_cols]
                vals += [float(row[c]) for c in ctrl_col_list]
                vals += [float(row[c]) if c is not None else 0.0 for c in gen_col_list]
                rows.append(vals)

        data = np.array(rows)
        time = data[:, 0]
        n_bus = len(bus_cols)
        n_ctrl = len(ctrl_col_list)
        bus_data = data[:, 1:1+n_bus]
        control_data = data[:, 1+n_bus:1+n_bus+n_ctrl]
        gen_data = data[:, 1+n_bus+n_ctrl:]

        return time, bus_data, control_data, gen_data, bus_names

    def load_and_prepare(self):
        """Load all cases and build concatenated datasets with 3D control.

        Each case contributes a contiguous time series. The control vector is
        3D: [u_load04, u_load16, u_load28], with only one channel nonzero per case.
        Temporal train/val/test split is applied within each case, then concatenated.
        """
        cfg = self.cfg
        data_dir = Path(cfg.data_dir)

        print(f"Loading {len(cfg.case_ids)} cases: {cfg.case_ids}")
        print(f"  Measurement types: {cfg.measurement_type}")

        # --- Load each case ---
        case_data = {}  # case_id -> {time, bus_data, control_norm, ctrl_steady, ...}
        common_t_end = float('inf')

        for case_id in cfg.case_ids:
            control_loads = CONTROL_LOAD_MAP[case_id]
            csv_path = data_dir / f"{case_id}.csv"
            print(f"\n  Loading {csv_path} (control: {control_loads})")

            time, bus_data, control_data, gen_data, raw_bus_names = self._parse_csv(
                csv_path, cfg.measurement_type[0], control_loads)
            bus_data_parts = [bus_data]
            for mtype in cfg.measurement_type[1:]:
                _, bd, _, _, _ = self._parse_csv(csv_path, mtype, control_loads)
                bus_data_parts.append(bd)
            bus_data = np.concatenate(bus_data_parts, axis=1)

            # Time windowing
            t_start = cfg.t_start if cfg.t_start is not None else time[0]
            t_end = cfg.t_end if cfg.t_end is not None else time[-1]
            mask = (time >= t_start) & (time <= t_end)
            time = time[mask]
            bus_data = bus_data[mask].astype(np.float32)
            control_data = control_data[mask]
            gen_data = gen_data[mask]

            # Normalize control (each column independently)
            t_dist_idx = np.searchsorted(time, cfg.t_disturbance)
            if t_dist_idx > 10:
                ctrl_steady = control_data[:t_dist_idx].mean(axis=0)
                gen_steady = gen_data[:t_dist_idx].mean(axis=0)
            else:
                ctrl_steady = control_data[:1].mean(axis=0)
                gen_steady = gen_data[:1].mean(axis=0)

            if cfg.control_normalize == "deviation":
                control_norm = (control_data - ctrl_steady) / (np.abs(ctrl_steady) + 1e-8)
                gen_norm = (gen_data - gen_steady) / (np.abs(gen_steady) + 1e-8)
            else:
                control_norm = control_data.copy()
                gen_norm = gen_data.copy()

            steady_str = ", ".join(f"{v:.1f}" for v in ctrl_steady)
            gen_steady_str = ", ".join(f"{v:.1f}" for v in gen_steady)
            print(f"    T={len(time)}, ctrl_steady=[{steady_str}] MW, "
                  f"gen_steady=[{gen_steady_str}] MW")
            common_t_end = min(common_t_end, time[-1])

            case_data[case_id] = {
                "time": time, "bus_data": bus_data,
                "control_norm": control_norm, "control_raw": control_data,
                "ctrl_steady": ctrl_steady, "control_load": control_loads,
                "gen_norm": gen_norm, "gen_raw": gen_data, "gen_steady": gen_steady,
            }

        if len(cfg.measurement_type) > 1:
            bus_names = [
                f"{name} [{self._SHORT_TYPE[t]}]"
                for t in cfg.measurement_type
                for name in raw_bus_names
            ]
        else:
            bus_names = raw_bus_names
        self.bus_names = bus_names  # same for all cases (same network)
        self.case_data = case_data

        # --- Truncate all cases to common time range ---
        # (case03 is longer, truncate to match case01/02)
        for case_id in cfg.case_ids:
            cd = case_data[case_id]
            mask = cd["time"] <= common_t_end
            cd["time"] = cd["time"][mask]
            cd["bus_data"] = cd["bus_data"][mask]
            cd["control_norm"] = cd["control_norm"][mask]
            cd["control_raw"] = cd["control_raw"][mask]
            cd["gen_norm"] = cd["gen_norm"][mask]
            cd["gen_raw"] = cd["gen_raw"][mask]

        # Get common dimensions
        T_per_case = len(case_data[cfg.case_ids[0]]["time"])
        M = case_data[cfg.case_ids[0]]["bus_data"].shape[1]
        dt = case_data[cfg.case_ids[0]]["time"][1] - case_data[cfg.case_ids[0]]["time"][0]
        fs = 1.0 / dt
        n_cases = len(cfg.case_ids)

        cfg.fs = fs
        cfg.n_pmu_total = M
        cfg.n_pmu_observed = cfg.n_observed

        print(f"\n  Common time range: T={T_per_case} per case, "
              f"M={M}, dt={dt:.4f}s, fs={fs:.1f}Hz")

        # Sensor locations — pick n_observed physical buses, then replicate per type
        n_types = len(cfg.measurement_type)
        n_buses_physical = M // n_types  # 39
        base_locs = np.linspace(0, n_buses_physical - 1, cfg.n_observed, dtype=int)
        base_locs = np.unique(base_locs)
        sensor_locs = np.concatenate([base_locs + t * n_buses_physical for t in range(n_types)])
        cfg.n_pmu_observed = len(sensor_locs)  # n_observed * n_types
        sensor_names = [self.bus_names[i] for i in sensor_locs]
        print(f"  Observed buses: {len(base_locs)} × {n_types} types = {len(sensor_locs)} sensor channels")
        print(f"  Bus indices:    {base_locs.tolist()}")
        print(f"  Sensor names:   {sensor_names}")

        # --- Low-pass filter + scale (fit scaler on all cases combined) ---
        cutoff = cfg.lf_cutoff_hz
        nyq = fs / 2.0

        all_bus_data = []
        all_bus_smooth = []
        for case_id in cfg.case_ids:
            x = case_data[case_id]["bus_data"]
            if cutoff < nyq * 0.95:
                b_filt, a_filt = butter(4, cutoff / nyq, btype='low')
                x_smooth = np.zeros_like(x)
                for col in range(M):
                    x_smooth[:, col] = filtfilt(b_filt, a_filt, x[:, col])
            else:
                x_smooth = x.copy()
            all_bus_data.append(x)
            all_bus_smooth.append(x_smooth)

        # Fit scaler on all smoothed data combined
        self.scaler = MinMaxScaler()
        self.scaler.fit(np.vstack(all_bus_smooth))

        # --- Build per-case windowed datasets, then concatenate ---
        lags = cfg.lags
        p = len(sensor_locs)
        n_usable_per_case = T_per_case - lags

        n_train_pc = int(n_usable_per_case * cfg.train_fraction)
        n_valid_pc = int(n_usable_per_case * cfg.valid_fraction)
        n_test_pc = n_usable_per_case - n_train_pc - n_valid_pc

        all_train_in, all_train_ctrl, all_train_out = [], [], []
        all_valid_in, all_valid_ctrl, all_valid_out = [], [], []
        all_test_in, all_test_ctrl, all_test_out = [], [], []

        # Per-case storage for evaluation
        self.per_case = {}

        for ci, case_id in enumerate(cfg.case_ids):
            x_full = all_bus_data[ci]
            x_smooth = all_bus_smooth[ci]
            x_full_scaled = self.scaler.transform(x_full)
            x_smooth_scaled = self.scaler.transform(x_smooth)

            # Build 5D control: 3 load channels + 2 generator active power channels (G 01, G 09)
            ctrl_3d = np.zeros((T_per_case, cfg.control_dim), dtype=np.float32)
            control_norm_case = case_data[case_id]["control_norm"]
            for col_idx, load_name in enumerate(CONTROL_LOAD_MAP[case_id]):
                ch = CONTROL_CHANNEL_MAP[load_name]
                ctrl_3d[:, ch] = control_norm_case[:, col_idx]
            gen_norm_case = case_data[case_id]["gen_norm"]
            for gen_idx, gen_name in enumerate(ALL_GENERATOR_NAMES):
                ch = GENERATOR_CHANNEL_MAP[gen_name]
                ctrl_3d[:, ch] = gen_norm_case[:, gen_idx]

            # Build windowed samples
            case_in = np.zeros((n_usable_per_case, lags, p), dtype=np.float32)
            case_ctrl = np.zeros((n_usable_per_case, lags, cfg.control_dim), dtype=np.float32)
            case_out = np.zeros((n_usable_per_case, M), dtype=np.float32)

            for i in range(n_usable_per_case):
                case_in[i] = x_full_scaled[i:i+lags, sensor_locs]
                case_ctrl[i] = ctrl_3d[i:i+lags]
                case_out[i] = x_smooth_scaled[i+lags-1]

            # Temporal split
            all_train_in.append(case_in[:n_train_pc])
            all_train_ctrl.append(case_ctrl[:n_train_pc])
            all_train_out.append(case_out[:n_train_pc])
            all_valid_in.append(case_in[n_train_pc:n_train_pc+n_valid_pc])
            all_valid_ctrl.append(case_ctrl[n_train_pc:n_train_pc+n_valid_pc])
            all_valid_out.append(case_out[n_train_pc:n_train_pc+n_valid_pc])
            all_test_in.append(case_in[n_train_pc+n_valid_pc:])
            all_test_ctrl.append(case_ctrl[n_train_pc+n_valid_pc:])
            all_test_out.append(case_out[n_train_pc+n_valid_pc:])

            # Store per-case data for evaluation
            self.per_case[case_id] = {
                "x_full": x_full,
                "x_full_scaled": x_full_scaled,
                "x_smooth_scaled": x_smooth_scaled,
                "time": case_data[case_id]["time"],
                "ctrl_3d": ctrl_3d,
                "ctrl_aligned": ctrl_3d[lags-1:lags-1+n_usable_per_case],
                "control_raw": case_data[case_id]["control_raw"],
                "control_norm": case_data[case_id]["control_norm"],
                "ctrl_steady": case_data[case_id]["ctrl_steady"],
                "gen_raw": case_data[case_id]["gen_raw"],
                "gen_norm": case_data[case_id]["gen_norm"],
                "n_train": n_train_pc,
                "n_valid": n_valid_pc,
                "n_test": n_test_pc,
                "case_in": case_in,
                "case_ctrl": case_ctrl,
                "case_out": case_out,
            }

        # Concatenate across cases
        self.lf_train = PMUTimeSeriesDataset(
            np.concatenate(all_train_in), np.concatenate(all_train_ctrl),
            np.concatenate(all_train_out))
        self.lf_valid = PMUTimeSeriesDataset(
            np.concatenate(all_valid_in), np.concatenate(all_valid_ctrl),
            np.concatenate(all_valid_out))
        self.lf_test = PMUTimeSeriesDataset(
            np.concatenate(all_test_in), np.concatenate(all_test_ctrl),
            np.concatenate(all_test_out))

        self.sensor_locs = sensor_locs
        self.dt = dt
        self.fs = fs
        self.n_train = n_train_pc * n_cases
        self.n_valid = n_valid_pc * n_cases
        self.n_test = n_test_pc * n_cases
        self.n_train_per_case = n_train_pc
        self.n_valid_per_case = n_valid_pc
        self.n_test_per_case = n_test_pc
        self.n_usable_per_case = n_usable_per_case
        self.lags = lags

        print(f"\n  Per-case splits: train={n_train_pc}, valid={n_valid_pc}, test={n_test_pc}")
        print(f"  Total: train={self.n_train}, valid={self.n_valid}, test={self.n_test}")
        return self

    def load_test_case(self, test_case_id):
        """Load a different case for cross-case generalization testing.

        Uses the same scaler and sensor locations as the training case.
        Returns a dict with test data arrays.
        """
        cfg = self.cfg
        data_dir = Path(cfg.data_dir)
        control_loads = CONTROL_LOAD_MAP[test_case_id]
        csv_path = data_dir / f"{test_case_id}.csv"

        print(f"\nLoading test case: {csv_path}")
        print(f"  Control loads: {control_loads}")

        time, bus_data, control_data, gen_data, _ = self._parse_csv(
            csv_path, cfg.measurement_type[0], control_loads)
        bus_data_parts = [bus_data]
        for mtype in cfg.measurement_type[1:]:
            _, bd, _, _, _ = self._parse_csv(csv_path, mtype, control_loads)
            bus_data_parts.append(bd)
        bus_data = np.concatenate(bus_data_parts, axis=1)

        # Time windowing (same as training)
        t_start = cfg.t_start if cfg.t_start is not None else time[0]
        t_end = cfg.t_end if cfg.t_end is not None else time[-1]
        mask = (time >= t_start) & (time <= t_end)
        time = time[mask]
        bus_data = bus_data[mask]
        control_data = control_data[mask]
        gen_data = gen_data[mask]

        # Normalize control (each column independently)
        t_dist_idx = np.searchsorted(time, cfg.t_disturbance)
        if t_dist_idx > 10:
            ctrl_steady = control_data[:t_dist_idx].mean(axis=0)
            gen_steady = gen_data[:t_dist_idx].mean(axis=0)
        else:
            ctrl_steady = control_data[:1].mean(axis=0)
            gen_steady = gen_data[:1].mean(axis=0)

        if cfg.control_normalize == "deviation":
            control_norm = (control_data - ctrl_steady) / (np.abs(ctrl_steady) + 1e-8)
            gen_norm = (gen_data - gen_steady) / (np.abs(gen_steady) + 1e-8)
        else:
            control_norm = control_data.copy()
            gen_norm = gen_data.copy()

        x_full = bus_data.astype(np.float32)
        x_full_scaled = self.scaler.transform(x_full)

        lags = cfg.lags
        T = len(time)
        n_usable = T - lags
        p = len(self.sensor_locs)
        M = bus_data.shape[1]

        # Build 5D control vector: 3 load channels + 2 generator active power channels (G 01, G 09)
        ctrl_3d = np.zeros((T, cfg.control_dim), dtype=np.float32)
        for col_idx, load_name in enumerate(control_loads):
            ch = CONTROL_CHANNEL_MAP[load_name]
            ctrl_3d[:, ch] = control_norm[:, col_idx]
        for gen_idx, gen_name in enumerate(ALL_GENERATOR_NAMES):
            ch = GENERATOR_CHANNEL_MAP[gen_name]
            ctrl_3d[:, ch] = gen_norm[:, gen_idx]

        all_in = np.zeros((n_usable, lags, p), dtype=np.float32)
        all_ctrl = np.zeros((n_usable, lags, cfg.control_dim), dtype=np.float32)
        all_out = np.zeros((n_usable, M), dtype=np.float32)

        for i in range(n_usable):
            all_in[i] = x_full_scaled[i:i+lags, self.sensor_locs]
            all_ctrl[i] = ctrl_3d[i:i+lags]
            all_out[i] = x_full_scaled[i+lags-1]

        ctrl_aligned = ctrl_3d[lags-1:lags-1+n_usable]

        test_ds = PMUTimeSeriesDataset(all_in, all_ctrl, all_out)

        print(f"  Test case: T={T}, n_usable={n_usable}")

        return {
            "dataset": test_ds,
            "time": time,
            "x_full": x_full,
            "x_full_scaled": x_full_scaled,
            "control_raw": control_data,
            "control_norm": control_norm,
            "ctrl_aligned": ctrl_aligned,
            "ctrl_steady": ctrl_steady,
            "case_id": test_case_id,
            "control_load": control_loads,  # active loads only
        }

    def prepare_hf_windows(self, lf_model, device):
        """Compute LF predictions and create HF window datasets."""
        if not self.cfg.enable_hf:
            self.lf_preds_all = self._compute_lf_preds(lf_model, device)
            print("  HF pathway disabled — skipping HF window preparation")
            return self

        cfg = self.cfg
        t_hf = cfg.t_hf
        lags = cfg.lags

        lf_preds = self._compute_lf_preds(lf_model, device)
        self.lf_preds_all = lf_preds

        N = len(lf_preds)
        n_win = N - t_hf + 1
        sensor_locs = self.sensor_locs

        obs_w = np.zeros((n_win, t_hf, len(sensor_locs)))
        full_w = np.zeros((n_win, t_hf, cfg.n_pmu_total))

        for i in range(n_win):
            full_slice = self.x_scaled[lags-1+i:lags-1+i+t_hf]
            lf_slice = lf_preds[i:i+t_hf]
            residual_full = full_slice - lf_slice
            obs_w[i] = residual_full[:, sensor_locs]
            full_w[i] = residual_full

        n_tr = max(1, self.n_train - t_hf + 1)
        n_va = max(1, self.n_valid)
        n_tr = min(n_tr, n_win)
        n_va_end = min(n_tr + n_va, n_win)

        self.hf_train = HFWindowDataset(obs_w[:n_tr], full_w[:n_tr])
        self.hf_valid = HFWindowDataset(obs_w[n_tr:n_va_end], full_w[n_tr:n_va_end])
        self.hf_test = HFWindowDataset(obs_w[n_va_end:], full_w[n_va_end:])

        print(f"  HF windows: train={len(self.hf_train)}, "
              f"valid={len(self.hf_valid)}, test={len(self.hf_test)}")
        return self

    def _compute_lf_preds(self, lf_model, device):
        """Compute LF predictions for all usable samples."""
        lf_model.eval()
        all_X = torch.cat([self.lf_train.X, self.lf_valid.X, self.lf_test.X])
        preds = []
        for i in range(0, len(all_X), 256):
            batch = all_X[i:i+256].to(device)
            with torch.no_grad():
                preds.append(lf_model(batch).cpu().numpy())
        return np.vstack(preds)


###############################################################################
# GRU LATENT NORMALIZATION
###############################################################################

def gru_normalize(z, z_train_ref):
    """Normalize latent trajectories to [-1, 1] using training min/max."""
    z_out = z.clone()
    for d in range(z.shape[1]):
        z_min = z_train_ref[:, d].min()
        z_max = z_train_ref[:, d].max()
        z_out[:, d] = (z_out[:, d] - z_min) / (z_max - z_min + 1e-10)
    z_out = 2.0 * z_out - 1.0
    return z_out


def gru_denormalize(z_normed, z_train_ref):
    """Reverse gru_normalize: [-1,1] -> original range."""
    z_out = z_normed.clone()
    for d in range(z_normed.shape[-1]):
        z_min = z_train_ref[:, d].min()
        z_max = z_train_ref[:, d].max()
        z_out[..., d] = (z_out[..., d] + 1.0) / 2.0 * (z_max - z_min + 1e-10) + z_min
    return z_out


###############################################################################
# TRAINING: LF PATHWAY WITH SINDYc
###############################################################################

def train_lf(model, train_ds, valid_ds, config, device):
    """Train the LF pathway with SINDYc regularization.

    Key difference from autonomous SINDy: the SINDy loss computation uses
    control values u(t) alongside latent states z(t) when building the
    library and integrating forward.
    """
    print("\n" + "="*60)
    print(f"Stage 1: Training LF Pathway  [{config.lf_mode}]")
    print("="*60)

    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.lf_lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)

    train_ld = DataLoader(train_ds, batch_size=config.lf_batch_size,
                          shuffle=(config.lf_mode != "sindyc_shred"))
    valid_ld = DataLoader(valid_ds, batch_size=config.lf_batch_size)

    use_sindy = (config.lf_mode == "sindyc_shred")
    dt_sindy = 1.0 / config.fs

    best_loss, best_state, patience_ctr = float('inf'), None, 0
    history = {"train": [], "valid": [], "sindy_loss": []}

    for ep in range(config.lf_epochs):
        model.train()
        tl, sl_accum = 0, 0

        for bx, bu, by in train_ld:
            bx, bu, by = bx.to(device), bu.to(device), by.to(device)

            pred = model(bx)
            l_recon = F.mse_loss(pred, by)

            l_sindy = torch.tensor(0.0, device=device)
            if use_sindy:
                # SINDYc regularization via multi-step Euler integration.
                #
                # Predict pf=2 steps ahead using 5 Euler substeps, matching
                # the reference SINDy-SHRED architecture. This longer prediction
                # horizon forces the latent space to have dynamics that are
                # locally accurate over multiple timesteps.
                #
                # bu has shape [B, lags, control_dim] — we use the LAST control
                # value in the lag window as u(t) for the current latent state.
                pf = 2  # prediction factor: predict 2 timesteps ahead
                z_batch = model.encode(bx)          # [B, latent_dim]
                u_batch = bu[:, -1, :]              # [B, control_dim] — control at current time

                if z_batch.shape[0] >= pf + 2:
                    z_current = z_batch[1:-pf]       # z at time i
                    z_target = z_batch[1+pf:]        # z at time i+pf (true target)
                    u_current = u_batch[1:-pf]       # u at time i

                    # Sub-stepped Euler: integrate from z_i forward by pf*dt
                    n_euler_steps = 5
                    dt_sub = dt_sindy * pf / n_euler_steps
                    z_pred = z_current
                    for _ in range(n_euler_steps):
                        dz = model.sindy_predict_dz(z_pred, u_current)
                        z_pred = z_pred + dt_sub * dz

                    l_sindy = F.mse_loss(z_pred, z_target)

            # Constant SINDy weight — no warmup, no ramp
            sindy_weight = config.sindy_regularization if use_sindy else 0.0
            loss = l_recon + sindy_weight * l_sindy

            opt.zero_grad()
            if not torch.isfinite(loss):
                model.zero_grad(set_to_none=True)
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tl += l_recon.item() * len(bx)
            sl_accum += l_sindy.item() * len(bx)

        tl /= len(train_ds)
        sl_accum /= len(train_ds)

        # Periodic SINDYc STLS: threshold then refit with control
        # With threshold=0, this only prunes exact-zero coefficients (numerical cleanup)
        if (use_sindy and (ep + 1) % config.sindy_thres_epoch == 0):
            model.apply_sindy_threshold(config.sindy_threshold)

            model.eval()
            with torch.no_grad():
                z_all = model.encode(train_ds.X.to(device))   # [N, latent_dim]
                # Control values at each sample's time step (last in lag window)
                u_all = train_ds.U[:, -1, :].to(device)  # [N, control_dim]

                if z_all.shape[0] >= 3:
                    # Central finite difference: dz/dt ≈ (z[i+1] - z[i-1]) / (2*dt)
                    dz_dt_all = (z_all[2:] - z_all[:-2]) / (2.0 * dt_sindy)
                    z_mid_all = z_all[1:-1]
                    u_mid_all = u_all[1:-1]
                    model.stls_refit(z_mid_all, dz_dt_all, u_mid_all)
            model.train()

        # Validation
        model.eval()
        vl = 0
        with torch.no_grad():
            for bx, bu, by in valid_ld:
                bx, by = bx.to(device), by.to(device)
                vl += F.mse_loss(model(bx), by).item() * len(bx)
        vl /= len(valid_ds)

        sched.step(vl)
        history["train"].append(tl)
        history["valid"].append(vl)
        history["sindy_loss"].append(sl_accum)

        if vl < best_loss:
            best_loss = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1

        if (ep+1) % 50 == 0 or ep == 0:
            sindy_str = f" sindy={sl_accum:.6f}" if use_sindy else ""
            print(f"  Epoch {ep+1:4d}: train={tl:.6f} valid={vl:.6f}"
                  f" (best={best_loss:.6f}){sindy_str}")
        if patience_ctr >= config.lf_patience:
            print(f"  Early stopping at epoch {ep+1}")
            break

    model.load_state_dict(best_state)
    model = model.to(device)
    print(f"  Best validation loss: {best_loss:.6f}")

    if use_sindy:
        Xi = (model.sindy_coefficients * model.sindy_mask).detach().cpu().numpy()
        n_active = int((np.abs(Xi) > 1e-10).sum())
        print(f"  SINDYc coefficients: {n_active}/{Xi.size} active terms")

    return history


###############################################################################
# POST-HOC SINDYc IDENTIFICATION
###############################################################################

def sindyc_posthoc_identify(model, train_ds, ctrl_aligned_train, config, device):
    """Post-hoc SINDYc identification on learned latent space.

    Uses PySINDy's built-in control support: model.fit(z, t, u=u).

    Args:
        model: trained SHREDNet
        train_ds: training dataset
        ctrl_aligned_train: [N_train, control_dim] control values aligned with samples
        config: pipeline config
        device: torch device

    Returns:
        z_normed_np: normalized latent [T, latent_dim]
        z_sim: SINDYc windowed rollout [T, latent_dim]
        sindy_info: dict with model info
    """
    import pysindy as ps

    model.eval()
    dt_sindy = 1.0 / config.fs

    # --- Step 1: Extract normalized GRU latent trajectories ---
    with torch.no_grad():
        all_z = model.encode(train_ds.X.to(device))

    z_normed = gru_normalize(all_z, all_z)
    z_np = z_normed.detach().cpu().numpy()
    T = len(z_np)

    # Control values for training samples [T, control_dim]
    u_train = ctrl_aligned_train[:T]
    if u_train.ndim == 1:
        u_train = u_train.reshape(-1, 1)

    diff_method = ps.differentiation.SmoothedFiniteDifference()
    feature_lib = ps.PolynomialLibrary(degree=config.sindy_poly_order)

    # --- Step 2: Fit STLSQ with control ---
    threshold = config.sindy_posthoc_threshold

    sindy_model = ps.SINDy(
        optimizer=ps.STLSQ(threshold=threshold, alpha=0.7),
        differentiation_method=diff_method,
        feature_library=feature_lib,
    )
    sindy_model.fit(z_np, t=dt_sindy, u=u_train)

    n_nonzero = np.count_nonzero(sindy_model.coefficients())
    print(f"  Post-hoc SINDYc: threshold={threshold:.4f}, "
          f"{n_nonzero}/{sindy_model.coefficients().size} active terms")

    # --- Step 3: Validate via windowed rollout (not global simulation) ---
    # The discovered ODE is locally accurate but may be globally unstable.
    # Windowed rollout is the intended deployment mode, so validate with it.
    z_sim = windowed_sindyc_rollout(
        sindy_model, z_np, u_train, dt_sindy,
        window_size=config.sindy_window_size,
        stride=config.sindy_window_stride)

    mse = float(np.mean((z_sim - z_np) ** 2))
    best_model = sindy_model

    # If windowed rollout MSE is terrible, try unthresholded fit
    if mse > 1.0 or np.isnan(mse):
        print(f"  WARNING: Thresholded model windowed MSE={mse:.4e}, "
              f"trying unthresholded fit.")
        ls_model = ps.SINDy(
            optimizer=ps.STLSQ(threshold=0.0, alpha=1.0),
            differentiation_method=diff_method,
            feature_library=feature_lib,
        )
        ls_model.fit(z_np, t=dt_sindy, u=u_train)

        z_sim_ls = windowed_sindyc_rollout(
            ls_model, z_np, u_train.flatten(), dt_sindy,
            window_size=config.sindy_window_size,
            stride=config.sindy_window_stride)
        mse_ls = float(np.mean((z_sim_ls - z_np) ** 2))

        if mse_ls < mse or np.isnan(mse):
            best_model = ls_model
            z_sim = z_sim_ls
            mse = mse_ls
            print(f"  Using unthresholded model (windowed MSE={mse:.4e})")
        else:
            print(f"  Keeping thresholded model (windowed MSE={mse:.4e})")

    Xi_posthoc = best_model.coefficients()
    n_active = int((np.abs(Xi_posthoc) > 1e-10).sum())
    n_total = Xi_posthoc.size

    print(f"  Post-hoc result: {n_active}/{n_total} active, "
          f"windowed MSE={mse:.4e}")
    print("  Discovered equations:")
    best_model.print()

    sindy_info = {
        "coefficients": Xi_posthoc,
        "n_active": n_active,
        "n_total": n_total,
        "threshold": threshold,
        "mse": mse,
        "model": best_model,
    }

    return z_np, z_sim, sindy_info


###############################################################################
# TRAINING: HF LAYERS (unchanged from reference, gated by enable_hf)
###############################################################################

def train_hf_layer(full_model, layer_idx, train_ds, valid_ds, config, device):
    """Train one HF peeling layer."""
    print(f"\n  --- HF Peel Layer {layer_idx+1} ---")

    hf_layer = full_model.hf_layers[layer_idx]
    sensor_idx = full_model.sensor_indices

    for p in full_model.parameters():
        p.requires_grad = False
    for p in hf_layer.parameters():
        p.requires_grad = True

    opt = torch.optim.Adam(hf_layer.parameters(), lr=config.hf_lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)

    train_ld = DataLoader(train_ds, batch_size=config.hf_batch_size, shuffle=True)
    valid_ld = DataLoader(valid_ds, batch_size=config.hf_batch_size)

    best_loss, best_state, pat = float('inf'), None, 0
    history = {"train": [], "valid": [], "sparsity": []}
    total_ep = config.hf_epochs + config.finetune_epochs

    for ep in range(total_ep):
        if ep < config.hf_warmup_epochs:
            lam = 0.0
        elif ep < config.hf_epochs:
            progress = (ep - config.hf_warmup_epochs) / max(
                1, config.hf_epochs - config.hf_warmup_epochs)
            lam = config.lambda_sparse * progress
        else:
            lam = config.lambda_sparse_finetune

        hf_layer.train()
        tl, sl, ns = 0, 0, 0
        for obs_w, full_w in train_ld:
            obs_w, full_w = obs_w.to(device), full_w.to(device)
            corr = hf_layer(obs_w)
            l_sensor = F.mse_loss(corr[:, :, sensor_idx], obs_w)
            l_full = F.mse_loss(corr, full_w)
            l_recon = 0.5 * l_sensor + 0.5 * l_full
            l_sparse = temporal_freq_sparsity(corr, config.fs, config.max_freq_hz)
            l_mag = mag_penalty(corr, config.mag_threshold)
            loss = l_recon + lam * l_sparse + config.lambda_mag * l_mag

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(hf_layer.parameters(), 1.0)
            opt.step()
            tl += l_recon.item() * len(obs_w)
            sl += l_sparse.item() * len(obs_w)
            ns += len(obs_w)
        tl /= ns
        sl /= ns

        hf_layer.eval()
        vl = 0
        with torch.no_grad():
            for obs_w, full_w in valid_ld:
                obs_w, full_w = obs_w.to(device), full_w.to(device)
                vl += F.mse_loss(hf_layer(obs_w), full_w).item() * len(obs_w)
        vl /= max(1, len(valid_ds))

        sched.step(vl)
        history["train"].append(tl)
        history["valid"].append(vl)
        history["sparsity"].append(sl)

        if vl < best_loss:
            best_loss = vl
            best_state = {k: v.cpu().clone() for k, v in hf_layer.state_dict().items()}
            pat = 0
        else:
            pat += 1

        if (ep+1) % 50 == 0 or ep == 0:
            phase = ("warm" if ep < config.hf_warmup_epochs
                     else ("main" if ep < config.hf_epochs else "fine"))
            print(f"    Ep {ep+1:4d} [{phase}]: recon={tl:.6f} sparse={sl:.4f} "
                  f"lam={lam:.4f} val={vl:.6f} gamma={hf_layer.gamma.item():.4f}")

        if pat >= config.hf_patience and ep > config.hf_warmup_epochs:
            print(f"    Early stopping at epoch {ep+1}")
            break

    if best_state:
        hf_layer.load_state_dict(best_state)
    for p in full_model.parameters():
        p.requires_grad = True
    print(f"    Best valid loss: {best_loss:.6f}")
    return history


###############################################################################


###############################################################################
# EVALUATION & VISUALIZATION (Multi-case)
###############################################################################

def evaluate_and_plot(full_model, data_prep, config, device, output_dir):
    """Per-case evaluation with windowed SINDYc rollout metrics.

    Plots: 01 reconstruction, 02 per-bus RMSE, 03 latent space,
           04 SINDYc coefficients, 05 control inputs, 07 RMSE summary,
           09 control inference — all per case.
    """
    output_dir = Path(output_dir)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    full_model.eval()
    scaler = data_prep.scaler

    # --- eval-time sensor noise (ablation hook): noise the SCALED observed
    #     sensor windows for every evaluated case; control inputs stay clean. ---
    if getattr(config, "noise_std", 0.0) and config.noise_std > 0:
        _rng = np.random.RandomState(config.seed * 1000 + 7)
        for _cid in config.case_ids:
            _ci = data_prep.per_case[_cid]["case_in"]
            data_prep.per_case[_cid]["case_in"] = (
                    _ci + _rng.randn(*_ci.shape).astype(_ci.dtype) * config.noise_std
            )
        print(f"  [noise] eval sensor noise std={config.noise_std} on {len(config.case_ids)} cases")

    use_sindy = (config.lf_mode == "sindyc_shred")
    lags = config.lags
    dt_plot = 1.0 / config.fs

    # --- Post-hoc SINDYc identification (all training data) ---
    sindy_info = None
    if use_sindy:
        ctrl_train_all = data_prep.lf_train.U[:, -1, :].numpy()
        z_shred, z_sim, sindy_info = sindyc_posthoc_identify(
            full_model.lf_model, data_prep.lf_train, ctrl_train_all, config, device)

    # --- Per-case evaluation ---
    all_metrics = {}

    for ci, case_id in enumerate(config.case_ids):
        pc = data_prep.per_case[case_id]
        print(f"\n  --- Evaluating {case_id} ---")

        x_full_scaled = pc["x_full_scaled"]
        ctrl_3d = pc["ctrl_aligned"]
        n_train = pc["n_train"]
        n_valid = pc["n_valid"]
        n_usable = data_prep.n_usable_per_case
        time_case = pc["time"]

        # LF predictions for this case
        case_X = torch.tensor(pc["case_in"], dtype=torch.float32)
        preds = []
        for i in range(0, len(case_X), 256):
            with torch.no_grad():
                preds.append(full_model.lf_model(case_X[i:i+256].to(device)).cpu().numpy())
        lf_preds_scaled = np.vstack(preds)

        gt_scaled = x_full_scaled[lags-1:lags-1+n_usable]
        lf_unscaled = scaler.inverse_transform(lf_preds_scaled)
        gt_unscaled = scaler.inverse_transform(gt_scaled)
        t_case = time_case[lags-1:lags-1+n_usable]
        t_train_end = t_case[n_train - 1]
        t_valid_end = t_case[n_train + n_valid - 1]

        test_start = n_train + n_valid
        test_lf = lf_unscaled[test_start:]
        test_gt = gt_unscaled[test_start:]
        recon_rmse = np.sqrt(np.mean((test_lf - test_gt)**2))
        per_bus_rmse = np.sqrt(np.mean((test_lf - test_gt)**2, axis=0))
        print(f"    Reconstruction RMSE (test): {recon_rmse:.6f}")

        # --- Plot 01: Reconstruction (all buses) ---
        n_show = config.n_pmu_total
        pmus = list(range(n_show))
        fig, axes = plt.subplots(n_show, 1, figsize=(14, 1.8 * n_show), sharex=True)
        if n_show == 1: axes = [axes]
        for row, s in enumerate(pmus):
            ax = axes[row]
            ax.plot(t_case, gt_unscaled[:, s], 'k', lw=0.6, alpha=0.7, label="Ground Truth")
            ax.plot(t_case, lf_unscaled[:, s], 'b--', lw=0.6, label="LF Reconstruction")
            ax.axvline(t_train_end, color='gray', ls=':', lw=0.8, alpha=0.5)
            ax.axvline(t_valid_end, color='gray', ls=':', lw=0.8, alpha=0.5)
            ax.axvline(config.t_disturbance, color='red', ls='--', lw=0.6, alpha=0.4)
            bus_name = data_prep.bus_names[s] if s < len(data_prep.bus_names) else f"Bus {s}"
            ax.set_ylabel(bus_name, fontsize=7, rotation=0, labelpad=45, va='center')
            ax.tick_params(axis='y', labelsize=6)
            if row == 0:
                ax.legend(fontsize=7, loc='upper right')
                ax.set_title(f"LF Reconstruction — {case_id}")
                ax.annotate("train", xy=(t_case[n_train//2], 1.02),
                            xycoords=("data", "axes fraction"), fontsize=7, color='gray')
                ax.annotate("val", xy=((t_train_end+t_valid_end)/2, 1.02),
                            xycoords=("data", "axes fraction"), fontsize=7, color='gray')
                ax.annotate("test", xy=((t_valid_end+t_case[-1])/2, 1.02),
                            xycoords=("data", "axes fraction"), fontsize=7, color='gray')
        axes[-1].set_xlabel("Time [s]")
        fig.tight_layout()
        fig.savefig(plot_dir / f"01_reconstruction_{case_id}.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # --- Save Plot 01 data as CSV ---
        df01 = {"time": t_case}
        for s in pmus:
            bus_name = data_prep.bus_names[s] if s < len(data_prep.bus_names) else f"Bus {s}"
            df01[f"{bus_name}_ground_truth"] = gt_unscaled[:, s]
            df01[f"{bus_name}_lf_recon"] = lf_unscaled[:, s]
        pd.DataFrame(df01).to_csv(
            plot_dir / f"01_reconstruction_{case_id}.csv", index=False)
        print(f"  Plot 01 ({case_id}) data saved as CSV")

        # --- Plot 02: Per-bus RMSE ---
        fig, ax = plt.subplots(figsize=(14, 3.5))
        ax.bar(range(config.n_pmu_total), per_bus_rmse, color='steelblue',
               edgecolor='k', linewidth=0.3, alpha=0.8)
        ax.set_xlabel("Bus Index"); ax.set_ylabel("RMSE (Hz)")
        ax.set_title(f"Per-Bus Test RMSE — {case_id}")
        fig.tight_layout()
        fig.savefig(plot_dir / f"02_per_bus_rmse_{case_id}.png", dpi=150)
        plt.close(fig)

        # --- Plot 03: Latent space with windowed rollout ---
        windowed_latent_rmse = float('nan')
        decoded_pred_rmse = float('nan')

        if use_sindy and sindy_info is not None and sindy_info["model"] is not None:
            with torch.no_grad():
                z_case = full_model.lf_model.encode(case_X.to(device))
                z_train_ref = full_model.lf_model.encode(
                    data_prep.lf_train.X.to(device))
            z_case_normed = gru_normalize(z_case, z_train_ref)
            z_case_np = z_case_normed.detach().cpu().numpy()

            sindy_model = sindy_info["model"]
            z_rollout = windowed_sindyc_rollout(
                sindy_model, z_case_np, ctrl_3d, dt_plot,
                window_size=config.sindy_window_size,
                stride=config.sindy_window_stride)

            # Latent-space rollout RMSE (test portion)
            z_test_enc = z_case_np[test_start:]
            z_test_roll = z_rollout[test_start:]
            windowed_latent_rmse = np.sqrt(np.mean((z_test_roll - z_test_enc)**2))
            print(f"    Latent rollout RMSE (test): {windowed_latent_rmse:.6f}")

            # Decoded prediction RMSE
            z_rollout_denorm = gru_denormalize(
                torch.tensor(z_rollout, dtype=torch.float32),
                z_train_ref.detach().cpu())
            with torch.no_grad():
                decoded_rollout_scaled = full_model.lf_model.decode(
                    z_rollout_denorm.to(device)).cpu().numpy()
            decoded_rollout_unscaled = scaler.inverse_transform(decoded_rollout_scaled)
            decoded_test = decoded_rollout_unscaled[test_start:]
            decoded_pred_rmse = np.sqrt(np.mean((decoded_test - test_gt)**2))
            print(f"    Decoded prediction RMSE (test): {decoded_pred_rmse:.6f}")

            # Plot
            fig, axes = plt.subplots(config.latent_dim + 1, 1,
                                     figsize=(14, 2.2 * (config.latent_dim + 1)),
                                     sharex=True)
            for i in range(config.latent_dim):
                axes[i].plot(t_case, z_case_np[:, i], 'b', lw=0.8, label='GRU encoder')
                axes[i].plot(t_case, z_rollout[:, i], 'k--', lw=0.8, label='SINDYc windowed ODE')
                axes[i].axvline(t_train_end, color='gray', ls=':', lw=0.8, alpha=0.5)
                axes[i].axvline(t_valid_end, color='gray', ls=':', lw=0.8, alpha=0.5)
                axes[i].axvline(config.t_disturbance, color='red', ls='--', lw=0.6, alpha=0.4)
                axes[i].set_ylabel(f"$z_{i}$")
                if i == 0:
                    axes[i].legend(fontsize=7)
            active_chs = [CONTROL_CHANNEL_MAP[ln] for ln in CONTROL_LOAD_MAP[case_id]]
            ctrl_plot = ctrl_3d[:, active_chs].sum(axis=1)
            ctrl_label = ", ".join(CONTROL_LOAD_MAP[case_id])
            axes[-1].plot(t_case, ctrl_plot, 'g', lw=1.0,
                          label=f'Load ({ctrl_label})')
            gen_ch_list = sorted(GENERATOR_CHANNEL_MAP.values())
            for gi, gch in enumerate(gen_ch_list):
                axes[-1].plot(t_case, ctrl_3d[:, gch], color='orange',
                              lw=0.5, alpha=0.6,
                              label='Generators (G01–G10)' if gi == 0 else '_')
            axes[-1].set_ylabel("Control (norm.)"); axes[-1].set_xlabel("Time [s]")
            axes[-1].legend(fontsize=7)
            axes[0].set_title(f"Latent Space — {case_id} "
                              f"(rollout RMSE={windowed_latent_rmse:.4f})")
            axes[0].annotate("train", xy=(t_case[n_train//2], 1.05),
                             xycoords=("data", "axes fraction"), fontsize=7, color='gray')
            axes[0].annotate("val", xy=((t_train_end+t_valid_end)/2, 1.05),
                             xycoords=("data", "axes fraction"), fontsize=7, color='gray')
            axes[0].annotate("test", xy=((t_valid_end+t_case[-1])/2, 1.05),
                             xycoords=("data", "axes fraction"), fontsize=7, color='gray')
            fig.tight_layout()
            fig.savefig(plot_dir / f"03_latent_space_{case_id}.png", dpi=150)
            plt.close(fig)

            # --- Save Plot 03 data as CSV ---
            df03 = {"time": t_case}
            for i in range(config.latent_dim):
                df03[f"z{i}_encoder"] = z_case_np[:, i]
                df03[f"z{i}_sindyc_ode"] = z_rollout[:, i]
            for k in range(config.control_dim):
                df03[f"u{k}"] = ctrl_3d[:, k]
            pd.DataFrame(df03).to_csv(
                plot_dir / f"03_latent_space_{case_id}.csv", index=False)
            print(f"  Plot 03 ({case_id}) data saved as CSV")

            # --- Plot 10: Decoded state reconstruction vs ODE rollout (all buses) ---
            # n_buses = config.n_pmu_total
            # fig, axes = plt.subplots(n_buses + 1, 1,
            #                          figsize=(14, 1.8 * (n_buses + 1)), sharex=True)
            # for row in range(n_buses):
            #     ax = axes[row]
            #     ax.plot(t_case, gt_unscaled[:, row], 'k', lw=0.8, alpha=0.7,
            #             label="Ground Truth", zorder=1)
            #     ax.plot(t_case, decoded_rollout_unscaled[:, row], 'r--', lw=0.8,
            #             label="SINDYc ODE decoded", zorder=2)
            #     ax.plot(t_case, lf_unscaled[:, row], 'b--', lw=0.8,
            #             label="GRU reconstruction", zorder=3)
            #     ax.axvline(t_train_end, color='gray', ls=':', lw=0.8, alpha=0.5)
            #     ax.axvline(t_valid_end, color='gray', ls=':', lw=0.8, alpha=0.5)
            #     ax.axvline(config.t_disturbance, color='red', ls='--', lw=0.6, alpha=0.4)
            #     bus_name = data_prep.bus_names[row] if row < len(data_prep.bus_names) else f"Bus {row}"
            #     ax.set_ylabel(bus_name, fontsize=7, rotation=0, labelpad=45, va='center')
            #     ax.tick_params(axis='y', labelsize=6)
            #     if row == 0:
            #         ax.legend(fontsize=7, loc='upper right')
            #         ax.set_title(f"State Reconstruction vs SINDYc ODE — {case_id}")
            #         ax.annotate("train", xy=(t_case[n_train//2], 1.02),
            #                     xycoords=("data", "axes fraction"), fontsize=7, color='gray')
            #         ax.annotate("val", xy=((t_train_end+t_valid_end)/2, 1.02),
            #                     xycoords=("data", "axes fraction"), fontsize=7, color='gray')
            #         ax.annotate("test", xy=((t_valid_end+t_case[-1])/2, 1.02),
            #                     xycoords=("data", "axes fraction"), fontsize=7, color='gray')
            # # Bottom panel: control input
            # ax = axes[-1]
            # inv_ch = {v: k for k, v in CONTROL_CHANNEL_MAP.items()}
            # for k in range(config.control_dim):
            #     load_name = inv_ch.get(k, f"ch{k}")
            #     ax.plot(t_case, ctrl_3d[:, k], lw=0.8,
            #             label=f'u{k} ({load_name})', alpha=0.85)
            # ax.axvline(t_train_end, color='gray', ls=':', lw=0.8, alpha=0.5)
            # ax.axvline(t_valid_end, color='gray', ls=':', lw=0.8, alpha=0.5)
            # ax.axvline(config.t_disturbance, color='red', ls='--', lw=0.6, alpha=0.4)
            # ax.set_ylabel("Control", fontsize=8)
            # ax.set_xlabel("Time [s]")
            # ax.legend(fontsize=7, loc='upper right')
            # fig.tight_layout()
            # fig.savefig(plot_dir / f"10_state_ode_{case_id}.png", dpi=150, bbox_inches='tight')
            # plt.close(fig)

        all_metrics[case_id] = {
            "recon_rmse": float(recon_rmse),
            "latent_rollout_rmse": float(windowed_latent_rmse),
            "decoded_pred_rmse": float(decoded_pred_rmse),
        }

        # Per-bus NRMSE (normalized by std of ground truth per bus on test portion)
        gt_std_per_bus = np.std(test_gt, axis=0)
        gt_std_per_bus = np.clip(gt_std_per_bus, 1e-10, None)  # avoid division by zero

        recon_nrmse_per_bus = np.sqrt(np.mean((test_lf - test_gt)**2, axis=0)) / gt_std_per_bus
        all_metrics[case_id]["recon_nrmse_mean"] = float(np.mean(recon_nrmse_per_bus))
        all_metrics[case_id]["recon_nrmse_std"] = float(np.std(recon_nrmse_per_bus))

        if use_sindy and sindy_info is not None and sindy_info["model"] is not None:
            decoded_nrmse_per_bus = np.sqrt(np.mean((decoded_test - test_gt)**2, axis=0)) / gt_std_per_bus
            all_metrics[case_id]["decoded_nrmse_mean"] = float(np.mean(decoded_nrmse_per_bus))
            all_metrics[case_id]["decoded_nrmse_std"] = float(np.std(decoded_nrmse_per_bus))

            # Latent NRMSE (normalized by std of encoder latent per dim on test portion)
            z_std_per_dim = np.std(z_test_enc, axis=0)
            z_std_per_dim = np.clip(z_std_per_dim, 1e-10, None)
            latent_nrmse_per_dim = np.sqrt(np.mean((z_test_roll - z_test_enc)**2, axis=0)) / z_std_per_dim
            all_metrics[case_id]["latent_nrmse_mean"] = float(np.mean(latent_nrmse_per_dim))
            all_metrics[case_id]["latent_nrmse_std"] = float(np.std(latent_nrmse_per_dim))
        else:
            all_metrics[case_id]["decoded_nrmse_mean"] = float('nan')
            all_metrics[case_id]["decoded_nrmse_std"] = float('nan')
            all_metrics[case_id]["latent_nrmse_mean"] = float('nan')
            all_metrics[case_id]["latent_nrmse_std"] = float('nan')

    # --- Plot 04: SINDYc coefficient matrix ---
    if use_sindy and sindy_info is not None:
        Xi = sindy_info["coefficients"]
        lib_names = sindy_info["model"].get_feature_names()
        z_var_names = [f"dz{i}/dt" for i in range(config.latent_dim)]
        # Xi shape: [latent_dim, lib_dim] — rows=equations, cols=library terms
        fig, ax = plt.subplots(figsize=(max(10, len(lib_names)*0.6),
                                        max(4, config.latent_dim * 0.6)))
        im = ax.imshow(Xi, aspect='auto', cmap='RdBu_r',
                       vmin=-np.max(np.abs(Xi)), vmax=np.max(np.abs(Xi)))
        ax.set_xticks(range(len(lib_names)))
        ax.set_xticklabels(lib_names, rotation=45, ha='right', fontsize=6)
        ax.set_yticks(range(config.latent_dim))
        ax.set_yticklabels(z_var_names, fontsize=8)
        ax.set_xlabel("Library terms", fontsize=8)
        ax.set_ylabel("Equation", fontsize=8)
        ax.set_title("SINDYc Coefficient Matrix (Post-hoc, all cases)")
        plt.colorbar(im, ax=ax, shrink=0.8)
        for i in range(Xi.shape[0]):       # i = equation index (row)
            for j in range(Xi.shape[1]):   # j = library term index (col)
                if abs(Xi[i, j]) > 1e-3:
                    ax.text(j, i, f"{Xi[i,j]:.2f}", ha='center', va='center',
                            fontsize=5, color='black')
        fig.tight_layout()
        fig.savefig(plot_dir / "04_sindyc_coefficients.png", dpi=150)
        plt.close(fig)
        print(f"  Plot 04 saved: SINDYc coefficients")

        # --- Save Plot 04 data as CSV (rows = equations, cols = library terms) ---
        pd.DataFrame(Xi, index=z_var_names, columns=lib_names).to_csv(
            plot_dir / "04_sindyc_coefficients.csv")
        print(f"  Plot 04 data saved as CSV")

    # --- Plot 05: Control inputs (all cases) ---
    fig, axes = plt.subplots(len(config.case_ids), 1,
                             figsize=(14, 2.5 * len(config.case_ids)), sharex=True)
    if len(config.case_ids) == 1: axes = [axes]
    for ci, case_id in enumerate(config.case_ids):
        pc = data_prep.per_case[case_id]
        ax = axes[ci]
        colors_ctrl = ['g', 'b', 'r']
        for col_idx, load_name in enumerate(CONTROL_LOAD_MAP[case_id]):
            ax.plot(pc["time"], pc["control_raw"][:, col_idx],
                    color=colors_ctrl[col_idx % len(colors_ctrl)], lw=1.0, label=load_name)
        if len(CONTROL_LOAD_MAP[case_id]) > 1:
            ax.legend(fontsize=7)
        ax.set_ylabel(f"{', '.join(CONTROL_LOAD_MAP[case_id])}\n[MW]", fontsize=8)
        ax.axvline(config.t_disturbance, color='red', ls='--', lw=0.6, alpha=0.4)
        if ci == 0: ax.set_title("Control Inputs — All Cases")
    axes[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(plot_dir / "05_control_inputs.png", dpi=150)
    plt.close(fig)
    print(f"  Plot 05 saved: control inputs")

    # --- Plot 07: NRMSE summary bar chart (mean ± std across buses/dims) ---
    case_names = list(all_metrics.keys())
    recon_means = [all_metrics[c]["recon_nrmse_mean"] for c in case_names]
    recon_stds = [all_metrics[c]["recon_nrmse_std"] for c in case_names]
    latent_means = [all_metrics[c]["latent_nrmse_mean"] for c in case_names]
    latent_stds = [all_metrics[c]["latent_nrmse_std"] for c in case_names]
    decoded_means = [all_metrics[c]["decoded_nrmse_mean"] for c in case_names]
    decoded_stds = [all_metrics[c]["decoded_nrmse_std"] for c in case_names]
    x_pos = np.arange(len(case_names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 4.5))
    b1 = ax.bar(x_pos - width, recon_means, width, yerr=recon_stds,
                capsize=3, label='Recon NRMSE', color='steelblue', alpha=0.85)
    b2 = ax.bar(x_pos, latent_means, width, yerr=latent_stds,
                capsize=3, label='Latent Rollout NRMSE', color='coral', alpha=0.85)
    b3 = ax.bar(x_pos + width, decoded_means, width, yerr=decoded_stds,
                capsize=3, label='Decoded Rollout Pred NRMSE', color='seagreen', alpha=0.85)
    ax.set_xticks(x_pos); ax.set_xticklabels(case_names)
    ax.set_ylabel("NRMSE (normalized by std)"); ax.set_title("Test-Set NRMSE Summary")
    ax.legend(fontsize=8)
    # Annotate mean values
    for bars, means in [(b1, recon_means), (b2, latent_means), (b3, decoded_means)]:
        for bar, val in zip(bars, means):
            if np.isfinite(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                        f'{val:.3f}', ha='center', va='bottom', fontsize=6)
    fig.tight_layout()
    fig.savefig(plot_dir / "07_rmse_summary.png", dpi=150)
    plt.close(fig)
    print(f"  Plot 07 saved: NRMSE summary")

    # --- Plot 09: Control inference per case ---
    if use_sindy and sindy_info is not None and sindy_info["model"] is not None:
        _plot_control_inference_multi(full_model, data_prep, sindy_info,
                                      config, device, plot_dir, all_metrics)

    # --- Save metrics ---
    metrics = {
        "per_case": all_metrics,
        "lf_mode": config.lf_mode,
        "case_ids": config.case_ids,
        "latent_dim": config.latent_dim,
        "control_dim": config.control_dim,
    }
    if use_sindy and sindy_info is not None:
        metrics["sindy_active_terms"] = sindy_info["n_active"]
        metrics["sindy_total_terms"] = sindy_info["n_total"]
        metrics["sindy_mse"] = sindy_info["mse"]
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  All plots and metrics saved to {output_dir}")
    return metrics


def _plot_input_vs_decoded(case_id, u_inferred, lf_unscaled, t_plot,
                           t_train_end, t_valid_end, config, data_prep, plot_dir):
    """Plot 12: two twin-axis panels, each with exactly two lines.
      Row 1 — estimated load signal (norm., left) vs decoded freq at load bus (Hz, right)
      Row 2 — estimated G 01 signal (norm., left) vs decoded freq at Bus 39 (Hz, right)
    Estimated signals come from SINDYc control inference (same as fig 09).
    """
    load_name, bus_label = _CASE_LOAD_BUS.get(case_id, ("Load 04", "Bus 04"))
    load_ch   = CONTROL_CHANNEL_MAP[load_name]
    gen01_ch  = GENERATOR_CHANNEL_MAP["G 01"]

    n_buses_phys = 39
    load_bus_idx = next(
        (i for i in range(n_buses_phys) if bus_label in data_prep.bus_names[i]), 3)
    bus39_idx = next(
        (i for i in range(n_buses_phys) if "Bus 39" in data_prep.bus_names[i]), 38)

    T = len(t_plot)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    def _panel(ax, sig_est, freq_dec, label_est, label_freq, title, color_est):
        axr = ax.twinx()
        ax.plot(t_plot, sig_est,  color=color_est,   lw=1.2, label=label_est)
        axr.plot(t_plot, freq_dec, color='royalblue', lw=1.0, ls='--', label=label_freq)
        ax.set_ylabel(label_est,  color=color_est,  fontsize=9)
        axr.set_ylabel(label_freq, color='royalblue', fontsize=9)
        ax.axvline(t_train_end,          color='gray', ls=':', lw=0.8, alpha=0.5)
        ax.axvline(t_valid_end,          color='gray', ls=':', lw=0.8, alpha=0.5)
        ax.axvline(config.t_disturbance, color='red',  ls='--', lw=0.6, alpha=0.4)
        lines = [l for l in ax.get_lines() + axr.get_lines()
                 if not l.get_label().startswith('_')]
        ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc='upper right')
        ax.set_title(title, fontsize=9)

    _panel(axes[0],
           u_inferred[:T, load_ch],
           lf_unscaled[:T, load_bus_idx],
           f"Estimated {load_name} (norm.)",
           f"Decoded freq {bus_label} [Hz]",
           f"Estimated {load_name} vs Decoded Freq at {bus_label} — {case_id}",
           'green')

    _panel(axes[1],
           u_inferred[:T, gen01_ch],
           lf_unscaled[:T, bus39_idx],
           "Estimated G 01 (norm.)",
           "Decoded freq Bus 39 [Hz]",
           f"Estimated G 01 vs Decoded Freq at Bus 39 — {case_id}",
           'darkorange')
    axes[1].set_xlabel("Time [s]")

    fig.tight_layout()
    fig.savefig(plot_dir / f"12_input_vs_decoded_{case_id}.png",
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Plot 12 ({case_id}): estimated input vs decoded frequency saved")


def _plot_control_inference_multi(full_model, data_prep, sindy_info,
                                  config, device, plot_dir, all_metrics):
    """Plot 09: Control inference per case using the shared SINDYc model."""
    sindy_model = sindy_info["model"]
    d_z = config.latent_dim
    dt = 1.0 / config.fs
    lags = config.lags

    Xi = sindy_model.coefficients()
    feature_names = sindy_model.get_feature_names()
    z_names = [f"x{i}" for i in range(d_z)]
    u_names = [f"u{k}" for k in range(config.control_dim)]

    A = np.zeros((d_z, d_z))
    B = np.zeros((d_z, config.control_dim))
    c = np.zeros(d_z)

    for i in range(d_z):
        for j, fname in enumerate(feature_names):
            fname_clean = fname.strip()
            if fname_clean == '1':
                c[i] = Xi[i, j]
            elif fname_clean in z_names:
                A[i, z_names.index(fname_clean)] = Xi[i, j]
            elif fname_clean in u_names:
                B[i, u_names.index(fname_clean)] = Xi[i, j]

    inv_ch_map = {v: k for k, v in CONTROL_CHANNEL_MAP.items()}
    for gen_name, ch in GENERATOR_CHANNEL_MAP.items():
        inv_ch_map[ch] = gen_name
    gen_chs = set(GENERATOR_CHANNEL_MAP.values())
    print(f"\n  Control inference — A cond={np.linalg.cond(A):.1f}")
    for k in range(config.control_dim):
        print(f"    B[:,{k}] ({inv_ch_map.get(k, f'ch{k}')}): {B[:, k]}")

    # B_pinv = np.linalg.pinv(B)

    lam_inv = 10#e-1  # tuning param
    B_pinv = np.linalg.solve(B.T @ B + lam_inv * np.eye(B.shape[1]), B.T)

    with torch.no_grad():
        z_train_ref = full_model.lf_model.encode(
            data_prep.lf_train.X.to(device))

    for ci, case_id in enumerate(config.case_ids):
        pc = data_prep.per_case[case_id]
        case_X = torch.tensor(pc["case_in"], dtype=torch.float32)
        ctrl_3d = pc["ctrl_aligned"]
        n_train = pc["n_train"]; n_valid = pc["n_valid"]
        time_case = pc["time"]

        with torch.no_grad():
            z_case = full_model.lf_model.encode(case_X.to(device))
        z_normed = gru_normalize(z_case, z_train_ref).detach().cpu().numpy()
        T = len(z_normed)

        dz_dt = np.zeros_like(z_normed)
        dz_dt[1:-1] = (z_normed[2:] - z_normed[:-2]) / (2.0 * dt)
        dz_dt[0] = (z_normed[1] - z_normed[0]) / dt
        dz_dt[-1] = (z_normed[-1] - z_normed[-2]) / dt

        residual = dz_dt - z_normed @ A.T - c[None, :]
        u_inferred = residual @ B_pinv.T

        # Decoded outputs for figure 12 (forward pass of the decoder)
        lf12 = []
        for i in range(0, len(case_X), 256):
            with torch.no_grad():
                lf12.append(full_model.lf_model(case_X[i:i+256].to(device)).cpu().numpy())
        lf_unscaled12 = data_prep.scaler.inverse_transform(np.vstack(lf12))

        active_chs = [CONTROL_CHANNEL_MAP[ln] for ln in CONTROL_LOAD_MAP[case_id]]

        # Per-channel RMSE and correlation (computed before plotting so titles can show them)
        per_ch_rmse = {}
        per_ch_corr = {}
        for k in range(config.control_dim):
            utk = ctrl_3d[:T, k]
            uik = u_inferred[:, k]
            per_ch_rmse[k] = float(np.sqrt(np.mean((uik - utk) ** 2)))
            per_ch_corr[k] = (float(np.corrcoef(uik, utk)[0, 1])
                              if np.std(utk) > 1e-10 and np.std(uik) > 1e-10 else 0.0)

        # Active-channel scalars (backward compat)
        u_true   = ctrl_3d[:T, active_chs[0]]
        u_inf_ci = u_inferred[:, active_chs[0]]
        rmse = per_ch_rmse[active_chs[0]]
        corr = per_ch_corr[active_chs[0]]

        t_plot = time_case[lags:lags+T]
        if len(t_plot) < T:
            t_plot = time_case[lags-1:lags-1+T]
        t_train_end = t_plot[n_train - 1]
        t_valid_end = t_plot[n_train + n_valid - 1]

        n_u = config.control_dim
        colors = plt.cm.tab20.colors if n_u <= 20 else [plt.cm.hsv(i / n_u) for i in range(n_u)]
        fig, axes = plt.subplots(n_u + 1, 1, figsize=(14, 3.0 * (n_u + 1)), sharex=True)

        for k in range(n_u):
            ax = axes[k]
            load_name = inv_ch_map.get(k, f"ch{k}")
            u_true_k = ctrl_3d[:T, k]
            u_inf_k  = u_inferred[:, k]
            ax.plot(t_plot, u_true_k, color=colors[k], lw=1.0,
                    label=f'True u{k} ({load_name})', alpha=0.9)
            ax.plot(t_plot, u_inf_k, color=colors[k], lw=0.8, ls='--',
                    label=f'Inferred û{k}', alpha=0.9)
            ax.axvline(t_train_end, color='gray', ls=':', lw=0.8, alpha=0.5)
            ax.axvline(t_valid_end, color='gray', ls=':', lw=0.8, alpha=0.5)
            ax.axvline(config.t_disturbance, color='red', ls='--', lw=0.6, alpha=0.4)
            ax.axhline(0, color='gray', ls='-', lw=0.3, alpha=0.3)
            ax.set_ylabel("Control (norm.)", fontsize=8)
            active_tag = (" [ACTIVE]" if k in active_chs
                         else " [GEN]" if k in gen_chs
                         else " [should be 0]")
            ax.set_title(
                f"u{k} — {load_name}{active_tag}  "
                f"RMSE={per_ch_rmse[k]:.4f}  corr={per_ch_corr[k]:.3f}",
                fontsize=8)
            ax.legend(fontsize=7, loc='upper right')
            if k == 0:
                ax.annotate("train", xy=(t_plot[n_train//2], 1.02),
                            xycoords=("data", "axes fraction"), fontsize=7, color='gray')
                ax.annotate("val", xy=((t_train_end+t_valid_end)/2, 1.02),
                            xycoords=("data", "axes fraction"), fontsize=7, color='gray')
                ax.annotate("test", xy=((t_valid_end+t_plot[-1])/2, 1.02),
                            xycoords=("data", "axes fraction"), fontsize=7, color='gray')

        # Bottom panel: inference error on the active channel only
        ax = axes[-1]
        ax.plot(t_plot, u_inf_ci - u_true, 'k-', lw=0.5, alpha=0.7)
        ax.axvline(t_train_end, color='gray', ls=':', lw=0.8, alpha=0.5)
        ax.axvline(t_valid_end, color='gray', ls=':', lw=0.8, alpha=0.5)
        ax.axhline(0, color='gray', ls='-', lw=0.3, alpha=0.3)
        active_ch_label = active_chs[0]
        ax.set_ylabel(f"Error û{active_ch_label} - u{active_ch_label}", fontsize=8)
        ax.set_xlabel("Time [s]")
        ctrl_label_title = ", ".join(CONTROL_LOAD_MAP[case_id])
        fig.suptitle(f"Control Inference — {case_id} ({ctrl_label_title})\n"
                     f"Active channel RMSE={rmse:.4f}, Correlation={corr:.4f}", fontsize=9)
        fig.tight_layout()
        fig.savefig(plot_dir / f"09_control_inference_{case_id}.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # --- Save Plot 09 data as CSV ---
        df09 = {"time": t_plot[:T]}
        for k in range(n_u):
            df09[f"u{k}_true"] = ctrl_3d[:T, k]
            df09[f"u{k}_inferred"] = u_inferred[:, k]
        pd.DataFrame(df09).to_csv(
            plot_dir / f"09_control_inference_{case_id}.csv", index=False)
        print(f"  Plot 09 ({case_id}) data saved as CSV")

        print(f"  Plot 09 ({case_id}) — control inference RMSE per channel:")
        for k in range(n_u):
            ch_name = inv_ch_map.get(k, f"ch{k}")
            tag = (" [ACTIVE]" if k in active_chs
                   else " [GEN]" if k in gen_chs else "")
            print(f"    ch{k:2d} ({ch_name}){tag}: "
                  f"RMSE={per_ch_rmse[k]:.4f}  corr={per_ch_corr[k]:.3f}")
        all_metrics[case_id]["ctrl_infer_rmse"]         = float(rmse)
        all_metrics[case_id]["ctrl_infer_corr"]         = float(corr)
        all_metrics[case_id]["ctrl_infer_rmse_per_ch"]  = per_ch_rmse
        all_metrics[case_id]["ctrl_infer_corr_per_ch"]  = per_ch_corr

        # Plot 11 — energy bar plot of each inferred control signal (test window only)
        test_mask = t_plot >= t_valid_end
        t_post = t_plot[test_mask]
        u_inf_post = u_inferred[test_mask, :]
        energies = [float(np.trapezoid(u_inf_post[:, k] ** 2, x=t_post)) for k in range(n_u)]
        ch_labels = [inv_ch_map.get(k, f"ch{k}") for k in range(n_u)]
        bar_colors = [colors[k % len(colors)] for k in range(n_u)]
        bar_alphas = [0.9 if k in active_chs else (0.65 if k in gen_chs else 0.3) for k in range(n_u)]

        fig11, ax11 = plt.subplots(figsize=(max(6, n_u * 1.8), 4))
        bars = ax11.bar(ch_labels, energies, color=bar_colors,
                        alpha=0.9, edgecolor='black', linewidth=0.7)
        for bar, alpha in zip(bars, bar_alphas):
            bar.set_alpha(alpha)
        for bar, energy, k in zip(bars, energies, range(n_u)):
            ax11.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(),
                      f"{energy:.3f}", ha='center', va='bottom', fontsize=8)
        ax11.set_xlabel("Control channel")
        ax11.set_ylabel(r"Energy  $\int \hat{u}_k^2\,dt$")
        ax11.set_title(f"Inferred Control Signal Energy — {case_id} ({ctrl_label_title})\n"
                       f"test window only  (opaque = active load, medium = generator, faded = inactive load)")
        fig11.tight_layout()
        fig11.savefig(plot_dir / f"11_Energy_{case_id}.png", dpi=150, bbox_inches='tight')
        plt.close(fig11)
        print(f"  Plot 11 ({case_id}): energies = { {ch_labels[k]: f'{energies[k]:.4f}' for k in range(n_u)} }")

        # Plot 12 — estimated input vs decoded frequency
        _plot_input_vs_decoded(case_id, u_inferred, lf_unscaled12, t_plot,
                               t_train_end, t_valid_end, config, data_prep, plot_dir)


###############################################################################
# MAIN PIPELINE
###############################################################################

def run_pipeline(config: PipelineConfig):
    """Execute the full SINDYc-SHRED pipeline."""
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = config.resolve_device()

    timer = TimingLogger()
    timer.start_total()

    print(f"Device: {device}")
    print(f"LF mode: {config.lf_mode}")
    print(f"Cases: {config.case_ids}")
    print(f"HF pathway: {'ENABLED' if config.enable_hf else 'DISABLED'}")

    output_dir = Path(config.output_dir) / "_".join(config.case_ids)
    output_dir.mkdir(parents=True, exist_ok=True)

    from datetime import datetime
    log_path = output_dir / f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    tee = TeeLogger(str(log_path))
    sys.stdout = tee

    print_computing_infrastructure(output_dir)

    timer.start("1. Data Loading & Preparation")
    prep = DataPreparer(config).load_and_prepare()
    timer.stop("1. Data Loading & Preparation")

    use_sindy = (config.lf_mode == "sindyc_shred")
    lf_model = SHREDNet(
        n_sensors=config.n_pmu_observed,
        state_dim=config.n_pmu_total,
        latent_dim=config.latent_dim,
        control_dim=config.control_dim,
        hidden_size=config.lstm_hidden,
        n_layers=config.lstm_layers,
        decoder_hidden=config.decoder_hidden,
        dropout=config.dropout,
        mode=config.lf_mode,
        sindy_poly_order=config.sindy_poly_order,
        sindy_include_sine=config.sindy_include_sine,
        sindy_include_cross_terms=config.sindy_include_cross_terms,
    )
    n_params = sum(p.numel() for p in lf_model.parameters())
    print(f"LF model parameters: {n_params:,}")

    param_breakdown = count_parameters_breakdown(lf_model)

    if use_sindy:
        lib_dim = sindyc_library_size(config.latent_dim, config.control_dim,
                                      config.sindy_poly_order,
                                      config.sindy_include_sine,
                                      config.sindy_include_cross_terms)
        lib_names = sindyc_library_names(config.latent_dim, config.control_dim,
                                         config.sindy_poly_order,
                                         config.sindy_include_sine,
                                         config.sindy_include_cross_terms)
        print(f"  SINDYc library size: {lib_dim}")
        print(f"  Library terms: {lib_names}")

    timer.start("2. LF Training")
    lf_hist = train_lf(lf_model, prep.lf_train, prep.lf_valid, config, device)
    timer.stop("2. LF Training")

    timer.start("3. LF Prediction")
    prep.lf_preds_all = prep._compute_lf_preds(lf_model, device)
    timer.stop("3. LF Prediction")

    n_peel = config.n_peel_layers if config.enable_hf else 0
    full_model = FullReconstructionModel(
        lf_model=lf_model,
        sensor_indices=prep.sensor_locs,
        n_total=config.n_pmu_total,
        t_hf=config.t_hf,
        n_peel_layers=n_peel,
        hf_conv_channels=config.hf_conv_channels,
        hf_conv_kernel=config.hf_conv_kernel,
        hf_mlp_hidden=config.hf_mlp_hidden,
        dropout=config.dropout,
    ).to(device)

    timer.start("4. Evaluation & Plotting")
    metrics = evaluate_and_plot(full_model, prep, config, device, output_dir)
    timer.stop("4. Evaluation & Plotting")

    # Inference latency
    timer.start("Inference Latency Measurement")
    full_model.eval()
    dummy = prep.lf_train.X[:1].to(device)
    # warmup
    for _ in range(10):
        with torch.no_grad():
            _ = full_model.lf_model(dummy)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    n_runs = 100
    for _ in range(n_runs):
        with torch.no_grad():
            _ = full_model.lf_model(dummy)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    inference_latency_ms = (time.time() - t0) / n_runs * 1000
    print(f"Inference latency: {inference_latency_ms:.2f} ms/sample")
    timer.stop("Inference Latency Measurement")

    timer.start("5. Saving")

    torch.save({
        'full_model': full_model.state_dict(),
        'config': vars(config),
        'sensor_locs': prep.sensor_locs,
        'lf_history': lf_hist,
    }, output_dir / 'checkpoint.pt')

    # Training curves
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    ax.plot(lf_hist["train"], label="train")
    ax.plot(lf_hist["valid"], label="valid")
    ax.set_title(f"LF Training [{config.lf_mode}]")
    ax.set_xlabel("Epoch"); ax.legend(); ax.set_yscale('log')
    if use_sindy and any(v > 0 for v in lf_hist["sindy_loss"]):
        ax2 = ax.twinx()
        ax2.plot(lf_hist["sindy_loss"], 'g--', alpha=0.5, label="SINDYc loss")
        ax2.set_ylabel("SINDYc loss", color='green')
        ax2.tick_params(axis='y', labelcolor='green')
    fig.tight_layout()
    fig.savefig(plot_dir / "00_training_curves.png", dpi=150)
    plt.close(fig)

    timer.stop("5. Saving")

    print(f"\nAll outputs saved to {output_dir}")
    print("DONE!")

    timer.print_summary()

    # Save hyperparameters
    with open(output_dir / "hyperparameters.json", "w") as f:
        cfg_dict = vars(config)
        cfg_dict = {k: v if not isinstance(v, torch.device) else str(v) for k, v in cfg_dict.items()}
        json.dump(cfg_dict, f, indent=2, default=str)

    # Save timing
    pd.DataFrame([timer.to_dict()]).to_csv(output_dir / "timing.csv", index=False)

    tee.close()
    return full_model, prep, metrics


def _update_hf_residuals(full_model, prep, n_active, config, device):
    """Recompute HF residuals after training layers 0..n_active-1."""
    full_model.eval()
    loader = DataLoader(prep.hf_train, batch_size=64)
    new_obs, new_full = [], []
    with torch.no_grad():
        for obs_w, full_w in loader:
            obs_w = obs_w.to(device)
            total_corr, _ = full_model.forward_hf(obs_w, n_layers=n_active)
            new_full_w = full_w.to(device) - total_corr
            new_obs_w = new_full_w[:, :, full_model.sensor_indices]
            new_obs.append(new_obs_w.cpu().numpy())
            new_full.append(new_full_w.cpu().numpy())
    prep.hf_train = HFWindowDataset(np.vstack(new_obs), np.vstack(new_full))
    loader = DataLoader(prep.hf_valid, batch_size=64)
    new_obs, new_full = [], []
    with torch.no_grad():
        for obs_w, full_w in loader:
            obs_w = obs_w.to(device)
            total_corr, _ = full_model.forward_hf(obs_w, n_layers=n_active)
            new_full_w = full_w.to(device) - total_corr
            new_obs_w = new_full_w[:, :, full_model.sensor_indices]
            new_obs.append(new_obs_w.cpu().numpy())
            new_full.append(new_full_w.cpu().numpy())
    prep.hf_valid = HFWindowDataset(np.vstack(new_obs), np.vstack(new_full))


###############################################################################
# CLI ENTRY POINT
###############################################################################

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="SINDYc-SHRED Pipeline for 39-Bus Power System")
    parser.add_argument("--cases", nargs='+', default=["case01", "case02", "case03", "case0102"],
                        help="Case IDs to train on (default: all four)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--lf-mode", default="sindyc_shred",
                        choices=["sindyc_shred", "vanilla_shred"])
    parser.add_argument("--measurement", nargs='+', default=["frequency", "voltage_magnitude"],
                        choices=["frequency", "voltage_magnitude", "angle"])
    parser.add_argument("--lf-epochs", type=int, default=1000)
    parser.add_argument("--enable-hf", action="store_true")
    parser.add_argument("--latent-dim", type=int, default=17) #17
    parser.add_argument("--n-observed", type=int, default=15) #15
    parser.add_argument("--lags", type=int, default=10) #10
    parser.add_argument("--poly-order", type=int, default=1)
    parser.add_argument("--t-start", type=float, default=10.0) #None
    parser.add_argument("--t-end", type=float, default=None)
    args = parser.parse_args()

    cfg = PipelineConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        case_ids=args.cases,
        measurement_type=args.measurement,
        lf_mode=args.lf_mode,
        lf_epochs=args.lf_epochs,
        enable_hf=args.enable_hf,
        latent_dim=args.latent_dim,
        n_observed=args.n_observed,
        lags=args.lags,
        sindy_poly_order=args.poly_order,
        t_start=args.t_start,
        t_end=args.t_end,
    )

    run_pipeline(cfg)