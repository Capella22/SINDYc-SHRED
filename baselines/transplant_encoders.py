"""
Encoder transplants: alternative backbones under the same SINDYc control head.

The head depends on the backbone only through the latent vector z(t), so a transplant has to keep reconstruction flowing through z, which is what forces z to be a faithful global coordinate.
DeepONet swaps both parts: its branch network flattens the lag window into a single z and its trunk decoder reconstructs the state from that vector.
Senseiver swaps the encoder only: its Perceiver-IO encoder produces a latent array that a projection head maps to z, but its native query decoder cross-attends output coordinates against the latent array and never consumes z, and it assumes a spatial coordinate that an arbitrary bus index does not provide, so the MLP decoder is kept.
For the same reason, sensor identity in the Senseiver encoder is a learned per-sensor embedding rather than a Fourier encoding of the bus index, while the lag axis keeps a Fourier encoding.
"""
from __future__ import annotations

import sys
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from main_pipeline import SHREDNet  # noqa: E402


# Fourier positional encoding, used by the DeepONet trunk and the Senseiver lag axis.
class FourierPE(nn.Module):
    def __init__(self, input_dim, num_frequencies=16, max_frequency=8.0, include_input=True):
        super().__init__()
        self.include_input = include_input
        freqs = 2.0 ** torch.linspace(0.0, math.log2(max_frequency), num_frequencies)
        self.register_buffer("freqs", freqs)
        self.output_dim = (input_dim if include_input else 0) + input_dim * 2 * num_frequencies

    def forward(self, coords):
        scaled = coords.unsqueeze(-1) * self.freqs * 2 * math.pi
        enc = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)
        enc = enc.view(*coords.shape[:-1], -1)
        if self.include_input:
            enc = torch.cat([coords, enc], dim=-1)
        return enc


# DeepONet transplant: encoder and decoder are both swapped.
class DeepONetSHRED(SHREDNet):
    """DeepONet branch encoder in place of the GRU, with the DeepONet trunk decoder.

    Both parts consume or produce the vector z, so reconstruction flows through z.
    decoder_mode "native" uses the trunk decoder x_hat = z @ trunk(coords)^T + b, and "ours" keeps the SHREDNet MLP decoder.
    """
    def __init__(self, n_sensors, state_dim, latent_dim, control_dim=5,
                 lags=10, branch_hidden=(256, 256), trunk_hidden=(256, 256),
                 trunk_pe_freqs=16, decoder_mode="native",
                 dropout=0.1, sindy_poly_order=1,
                 sindy_include_sine=False, sindy_include_cross_terms=False,
                 **shred_kwargs):
        super().__init__(
            n_sensors=n_sensors, state_dim=state_dim, latent_dim=latent_dim,
            control_dim=control_dim, dropout=dropout, mode="sindyc_shred",
            sindy_poly_order=sindy_poly_order,
            sindy_include_sine=sindy_include_sine,
            sindy_include_cross_terms=sindy_include_cross_terms,
            **shred_kwargs,
        )
        self.lags = lags
        self.decoder_mode = decoder_mode
        self.state_dim = state_dim

        del self.rnn
        del self.rnn_to_latent
        branch_in = n_sensors * lags
        layers, prev = [], branch_in
        for h in branch_hidden:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, latent_dim))
        self.branch_net = nn.Sequential(*layers)

        if decoder_mode == "native":
            self.pe = FourierPE(1, num_frequencies=trunk_pe_freqs, include_input=True)
            t_in = self.pe.output_dim
            layers, prev = [], t_in
            for h in trunk_hidden:
                layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
                prev = h
            layers.append(nn.Linear(prev, latent_dim))
            self.trunk_net = nn.Sequential(*layers)
            self.don_bias = nn.Parameter(torch.zeros(1))
            coords = torch.linspace(0, 1, state_dim).unsqueeze(-1)
            self.register_buffer("coord_grid", coords)
            self.decoder = nn.Identity()   # the parent MLP decoder is unused here

    def encode(self, x):
        B = x.shape[0]
        return self.branch_net(x.reshape(B, -1))           # [B, dz]

    def encode_sequence(self, x):
        return self.encode(x).unsqueeze(1)

    def decode(self, z):
        if self.decoder_mode == "ours":
            return self.decoder(z)
        trunk = self.trunk_net(self.pe(self.coord_grid))   # [state_dim, dz]
        return z @ trunk.T + self.don_bias                 # [B, state_dim]

    def forward(self, x):
        return self.decode(self.encode(x))


# Senseiver transplant: the encoder is swapped and the MLP decoder is kept.
class _CrossAttn(nn.Module):
    def __init__(self, q_dim, kv_dim, n_heads=4, head_dim=32):
        super().__init__()
        inner = n_heads * head_dim
        self.n_heads, self.head_dim, self.scale = n_heads, head_dim, head_dim ** -0.5
        self.to_q = nn.Linear(q_dim, inner, bias=False)
        self.to_k = nn.Linear(kv_dim, inner, bias=False)
        self.to_v = nn.Linear(kv_dim, inner, bias=False)
        self.to_out = nn.Linear(inner, q_dim)

    def forward(self, q, kv):
        B, Nq, _ = q.shape
        Nk = kv.shape[1]
        h, d = self.n_heads, self.head_dim
        Q = self.to_q(q).view(B, Nq, h, d).transpose(1, 2)
        K = self.to_k(kv).view(B, Nk, h, d).transpose(1, 2)
        V = self.to_v(kv).view(B, Nk, h, d).transpose(1, 2)
        att = (Q @ K.transpose(-1, -2)) * self.scale
        att = att.softmax(dim=-1)
        out = (att @ V).transpose(1, 2).reshape(B, Nq, h * d)
        return q + self.to_out(out)


class SenseiverSHRED(SHREDNet):
    """Perceiver-IO attention encoder and projection head in place of the GRU, with the MLP decoder kept.

    Reconstruction is decode(encode(x)) and therefore flows through z, which anchors it as the SINDy coordinate, and sensor identity is a learned embedding; the native query decoder is not used, as explained in the module header.
    """
    def __init__(self, n_sensors, state_dim, latent_dim, control_dim=5,
                 lags=10, num_latents=32, latent_ch=64, n_blocks=2,
                 lag_pe_freqs=8, sensor_emb_dim=16, proj_hidden=(128,),
                 latent_var_floor=1e-3, decoder_mode="ours", dropout=0.1,
                 sindy_poly_order=1, sindy_include_sine=False,
                 sindy_include_cross_terms=False, **shred_kwargs):
        super().__init__(
            n_sensors=n_sensors, state_dim=state_dim, latent_dim=latent_dim,
            control_dim=control_dim, dropout=dropout, mode="sindyc_shred",
            sindy_poly_order=sindy_poly_order,
            sindy_include_sine=sindy_include_sine,
            sindy_include_cross_terms=sindy_include_cross_terms,
            **shred_kwargs,
        )
        self.lags = lags
        self.n_sensors = n_sensors
        self.state_dim = state_dim
        self.decoder_mode = "ours"
        self.use_array_decoder = False
        self.latent_var_floor = latent_var_floor
        self.num_latents = num_latents
        self.latent_ch = latent_ch

        # The GRU is removed and the parent MLP decoder is kept.
        del self.rnn
        del self.rnn_to_latent

        # Token features: value, Fourier encoding of the lag, and the learned sensor embedding.
        self.lag_pe = FourierPE(1, num_frequencies=lag_pe_freqs, include_input=True)
        self.sensor_embedding = nn.Embedding(n_sensors, sensor_emb_dim)

        # Token order follows x.reshape(B, lags*p), so token k has lag k//p and sensor k%p.
        lag_lin = torch.linspace(0, 1, lags)
        lag_per_token = lag_lin.repeat_interleave(n_sensors).unsqueeze(-1)   # [lags*p, 1]
        self.register_buffer("lag_pe_feat", self.lag_pe(lag_per_token))      # [lags*p, lag_pe_dim]
        sensor_idx = torch.arange(n_sensors).repeat(lags).long()            # [lags*p]
        self.register_buffer("sensor_idx", sensor_idx)

        tok_dim = 1 + self.lag_pe.output_dim + sensor_emb_dim
        self.tok_proj = nn.Linear(tok_dim, latent_ch)

        self.latent_array = nn.Parameter(torch.empty(num_latents, latent_ch).normal_(0, 0.02))
        self.cross = _CrossAttn(latent_ch, latent_ch)
        self.self_blocks = nn.ModuleList([_CrossAttn(latent_ch, latent_ch) for _ in range(n_blocks)])

        flat = num_latents * latent_ch
        layers, prev = [], flat
        for h in proj_hidden:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, latent_dim))
        self.proj_head = nn.Sequential(*layers)
        self.latent_ln = nn.LayerNorm(latent_dim)

    def _encode_array(self, x):
        """x: [B, lags, p] -> latent array [B, num_latents, latent_ch]."""
        B = x.shape[0]
        vals = x.reshape(B, -1, 1)                                   # [B, lags*p, 1]
        sens = self.sensor_embedding(self.sensor_idx)               # [lags*p, emb]
        side = torch.cat([self.lag_pe_feat, sens], dim=-1)         # [lags*p, lag_pe+emb]
        side = side.unsqueeze(0).expand(B, -1, -1)
        tokens = self.tok_proj(torch.cat([vals, side], dim=-1))     # [B, lags*p, ch]
        lat = self.latent_array.unsqueeze(0).expand(B, -1, -1)
        lat = self.cross(lat, tokens)
        for blk in self.self_blocks:
            lat = blk(lat, lat)
        return lat                                                  # [B, num_latents, ch]

    def encode(self, x):
        B = x.shape[0]
        z = self.proj_head(self._encode_array(x).reshape(B, -1))
        return self.latent_ln(z)

    def encode_sequence(self, x):
        return self.encode(x).unsqueeze(1)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))

    def latent_variance_penalty(self, z):
        var = z.var(dim=0)
        return F.relu(self.latent_var_floor - var).mean()


# Diagnostics, used by run_transplant.
def latent_variance_stats(z: torch.Tensor) -> dict:
    with torch.no_grad():
        var = z.var(dim=0).detach().cpu().numpy()
    return {"z_var_mean": float(np.mean(var)), "z_var_std": float(np.std(var)),
            "z_var_min": float(np.min(var)), "z_var_max": float(np.max(var))}


def equation_row_max_corr(coeff_matrix: np.ndarray) -> float:
    """Largest absolute pairwise correlation between equation rows, so Xi.T is passed to put one equation per row.

    A value near one indicates near-duplicate equations.
    """
    C = np.asarray(coeff_matrix, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] < 2:
        return float("nan")
    C = C - C.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(C, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1e-12
    corr = np.abs((C / norms) @ (C / norms).T)
    np.fill_diagonal(corr, 0.0)
    return float(corr.max())


def build_transplant(kind: str, *, n_sensors, state_dim, latent_dim,
                     control_dim, lags, decoder_mode="native",
                     dropout=0.1, sindy_poly_order=1,
                     sindy_include_cross_terms=False, **kw):
    common = dict(n_sensors=n_sensors, state_dim=state_dim, latent_dim=latent_dim,
                  control_dim=control_dim, lags=lags, dropout=dropout,
                  sindy_poly_order=sindy_poly_order,
                  sindy_include_cross_terms=sindy_include_cross_terms)
    if kind == "deeponet":
        return DeepONetSHRED(decoder_mode=decoder_mode, **common, **kw)
    if kind == "senseiver":
        return SenseiverSHRED(decoder_mode="ours", **common, **kw)
    raise ValueError(f"unknown transplant kind: {kind}")
