"""
Reconstruction-only baselines: Senseiver, FNO and DeepONet.

They reconstruct the full state from sparse sensor windows and carry no forcing operator, so they are scored on reconstruction RMSE and cannot infer the control.
The input is a [lags, p] sensor window and the target the full scaled state, with training on the concatenated train split and evaluation on each case's test window.
FNO expects a full field, so the observed channels are written into a zero-filled full-length vector together with a binary mask channel.
"""
from __future__ import annotations

import sys
import math
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
for p in (str(_HERE), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
import baseline_common as bc


# CONFIG
@dataclass
class ReconConfig:
    methods: List[str] = field(default_factory=lambda: ["senseiver", "fno", "deeponet"])
    seeds: List[int] = field(default_factory=lambda: list(bc.DEFAULT_SEEDS))
    cases: List[str] = field(default_factory=lambda: list(bc.BASELINE_CFG["case_ids"]))
    epochs: int = 600
    batch_size: int = 64
    lr: float = 1e-3
    patience: int = 60
    latent_dim: int = 64
    out_root: Optional[Path] = None


# Models. The state is treated as M channels along the bus-index axis.
class FourierPE1D(nn.Module):
    def __init__(self, num_frequencies=16, max_frequency=8.0):
        super().__init__()
        freqs = 2.0 ** torch.linspace(0, math.log2(max_frequency), num_frequencies)
        self.register_buffer("freqs", freqs)
        self.output_dim = 1 + 2 * num_frequencies

    def forward(self, coords):           # coords [N,1]
        s = coords * self.freqs * 2 * math.pi
        return torch.cat([coords, torch.sin(s), torch.cos(s)], dim=-1)


class DeepONetRecon(nn.Module):
    """Branch network over the sensor window combined with a trunk network over the bus coordinate, giving the full state."""
    def __init__(self, n_sensors, lags, state_dim, latent_dim=64,
                 branch_hidden=(256, 256), trunk_hidden=(256, 256), dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        b_in = n_sensors * lags
        layers, prev = [], b_in
        for h in branch_hidden:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, latent_dim))
        self.branch = nn.Sequential(*layers)
        self.pe = FourierPE1D()
        layers, prev = [], self.pe.output_dim
        for h in trunk_hidden:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, latent_dim))
        self.trunk = nn.Sequential(*layers)
        self.bias = nn.Parameter(torch.zeros(1))
        coords = torch.linspace(0, 1, state_dim).unsqueeze(-1)
        self.register_buffer("coords", coords)

    def forward(self, x):                # x [B, lags, p]
        B = x.shape[0]
        b = self.branch(x.reshape(B, -1))          # [B, dz]
        t = self.trunk(self.pe(self.coords))       # [M, dz]
        return b @ t.T + self.bias                  # [B, M]


class FNORecon(nn.Module):
    """Masked FNO over the bus-index axis.

    The input is lifted to a full-length field with the observed channels filled and the rest zero, together with a mask channel and lag statistics, and 1-D spectral convolutions are applied along the state axis.
    """
    def __init__(self, n_sensors, lags, state_dim, sensor_locs,
                 width=64, modes=16, n_layers=4):
        super().__init__()
        self.state_dim = state_dim
        self.register_buffer("sensor_locs", torch.tensor(sensor_locs, dtype=torch.long))
        self.modes = modes
        # Input channels: last-frame value, mask, and lag mean, all zero-filled off the sensors.
        in_ch = 3
        self.lift = nn.Conv1d(in_ch, width, 1)
        self.spectral_w = nn.ParameterList([
            nn.Parameter(torch.randn(width, width, modes, dtype=torch.cfloat) * (1.0 / (width * width)))
            for _ in range(n_layers)])
        self.convs = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv1d(width, 128, 1), nn.GELU(), nn.Conv1d(128, 1, 1))

    def _spectral(self, x, w):
        B, C, N = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        out_ft = torch.zeros(B, C, x_ft.shape[-1], dtype=torch.cfloat, device=x.device)
        m = min(self.modes, x_ft.shape[-1])
        out_ft[:, :, :m] = torch.einsum("bix,iox->box", x_ft[:, :, :m], w[:, :, :m])
        return torch.fft.irfft(out_ft, n=N, dim=-1)

    def forward(self, x):                # x [B, lags, p]
        B = x.shape[0]
        M = self.state_dim
        last = torch.zeros(B, M, device=x.device)
        mean = torch.zeros(B, M, device=x.device)
        mask = torch.zeros(B, M, device=x.device)
        last[:, self.sensor_locs] = x[:, -1, :]
        mean[:, self.sensor_locs] = x.mean(dim=1)
        mask[:, self.sensor_locs] = 1.0
        h = torch.stack([last, mask, mean], dim=1)     # [B, 3, M]
        h = self.lift(h)
        for w, c in zip(self.spectral_w, self.convs):
            h = F.gelu(self._spectral(h, w) + c(h))
        return self.proj(h).squeeze(1)                  # [B, M]


class SenseiverRecon(nn.Module):
    """Compact Perceiver-IO: tokens of sensor readings and positional encodings are cross-attended into a latent array, which is queried at the bus coordinates to give the full state.

    The attention block is imported from transplant_encoders.
    """
    def __init__(self, n_sensors, lags, state_dim, num_latents=32, latent_ch=64,
                 n_blocks=2, dropout=0.1):
        super().__init__()
        from transplant_encoders import _CrossAttn, FourierPE
        self.state_dim = state_dim
        self.in_pe = FourierPE(2, num_frequencies=8, include_input=True)
        self.tok = nn.Linear(1 + self.in_pe.output_dim, latent_ch)
        self.latent = nn.Parameter(torch.empty(num_latents, latent_ch).normal_(0, 0.02))
        self.cross = _CrossAttn(latent_ch, latent_ch)
        self.blocks = nn.ModuleList([_CrossAttn(latent_ch, latent_ch) for _ in range(n_blocks)])
        self.out_pe = FourierPE(1, num_frequencies=8, include_input=True)
        self.q = nn.Linear(self.out_pe.output_dim, latent_ch)
        self.dec_cross = _CrossAttn(latent_ch, latent_ch)
        self.head = nn.Linear(latent_ch, 1)
        ll = torch.linspace(0, 1, lags); ss = torch.linspace(0, 1, n_sensors)
        gl, gs = torch.meshgrid(ll, ss, indexing="ij")
        self.register_buffer("tok_coords", torch.stack([gl, gs], -1).reshape(-1, 2))
        self.register_buffer("state_coords", torch.linspace(0, 1, state_dim).unsqueeze(-1))

    def forward(self, x):                # x [B, lags, p]
        B = x.shape[0]
        vals = x.reshape(B, -1, 1)
        pe = self.in_pe(self.tok_coords).unsqueeze(0).expand(B, -1, -1)
        tokens = self.tok(torch.cat([vals, pe], -1))
        lat = self.latent.unsqueeze(0).expand(B, -1, -1)
        lat = self.cross(lat, tokens)
        for blk in self.blocks:
            lat = blk(lat, lat)
        q = self.q(self.out_pe(self.state_coords)).unsqueeze(0).expand(B, -1, -1)
        out = self.dec_cross(q, lat)
        return self.head(out).squeeze(-1)               # [B, M]


def _build_model(method, data, cfg: ReconConfig):
    p = data.n_obs; M = data.n_state; lags = data.cfg.lags
    if method == "deeponet":
        return DeepONetRecon(p, lags, M, latent_dim=cfg.latent_dim)
    if method == "fno":
        return FNORecon(p, lags, M, sensor_locs=data.sensor_locs)
    if method == "senseiver":
        return SenseiverRecon(p, lags, M)
    raise ValueError(method)


# Training and per-case test reconstruction.
def _train_recon(model, data, cfg: ReconConfig, device):
    Xtr = data.prep.lf_train.X.detach().float()
    Ytr = data.prep.lf_train.Y.detach().float()
    Xva = data.prep.lf_valid.X.detach().float()
    Yva = data.prep.lf_valid.Y.detach().float()
    tr = DataLoader(TensorDataset(Xtr, Ytr), batch_size=cfg.batch_size, shuffle=True)
    va = DataLoader(TensorDataset(Xva, Yva), batch_size=cfg.batch_size)

    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)
    best, best_state, pat = float("inf"), None, 0
    for ep in range(cfg.epochs):
        model.train()
        for bx, by in tr:
            bx, by = bx.to(device), by.to(device)
            loss = F.mse_loss(model(bx), by)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval(); vl = 0.0
        with torch.no_grad():
            for bx, by in va:
                bx, by = bx.to(device), by.to(device)
                vl += F.mse_loss(model(bx), by).item() * len(bx)
        vl /= len(Xva); sched.step(vl)
        if vl < best:
            best, best_state, pat = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            pat += 1
        if (ep + 1) % 50 == 0 or ep == 0:
            print(f"    epoch {ep+1}: valid_mse={vl:.6f} (best={best:.6f})")
        if pat >= cfg.patience:
            print(f"    early stop @ {ep+1}"); break
    model.load_state_dict(best_state)
    return model


def run_method(method: str, cfg: ReconConfig):
    method_name = f"recon_{method}"

    def run_one(seed: int, run_dir: Path):
        data = bc.build_prepared_data(seed=seed)
        device = data.device
        model = _build_model(method, data, cfg)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  [{method}] params={n_params:,}")
        model = _train_recon(model, data, cfg, device)

        per_case = {}
        model.eval()
        for cid in cfg.cases:
            pc = data.case(cid)
            n_tr, n_va = pc["n_train"], pc["n_valid"]
            X_case = torch.tensor(pc["case_in"], dtype=torch.float32)
            Y_case = pc["case_out"]
            with torch.no_grad():
                preds = []
                for i in range(0, len(X_case), 256):
                    preds.append(model(X_case[i:i+256].to(device)).cpu().numpy())
                pred = np.vstack(preds)
            # Test window only, the same slice the pipeline scores recon_rmse on.
            test_pred = pred[n_tr + n_va:]
            test_gt = Y_case[n_tr + n_va:]
            rm = bc.recon_rmse_from_arrays(test_gt, test_pred)
            per_case[cid] = {
                "recon_rmse": rm["recon_rmse"],
                "recon_nrmse_mean": rm["recon_nrmse_mean"],
            }
            bc.save_arrays(run_dir, f"recon_{method}_{cid}",
                           pred=pred, gt=Y_case, n_train=np.array([n_tr]),
                           n_valid=np.array([n_va]))
            print(f"  [{method}|{cid}] recon_rmse(test)={rm['recon_rmse']:.6f} "
                  f"nrmse={rm['recon_nrmse_mean']:.4f}")
        return per_case, {"method": method, "control_capable": False}

    bc.run_seeded(method_name, run_one, seeds=cfg.seeds,
                  out_root=cfg.out_root or bc.RESULTS_ROOT)


def main(cfg: ReconConfig = None):
    cfg = cfg or ReconConfig()
    for m in cfg.methods:
        run_method(m, cfg)


if __name__ == "__main__":
    main(ReconConfig())
