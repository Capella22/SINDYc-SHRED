"""
Alternative layouts to the single-overlay reconstruction figure, for when the reconstructions overlap because they agree closely with the ground truth.
Two styles are written per backbone pair: stacked panels, one per method with a ground-truth reference, and a single panel holding the reconstruction error of each method.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
for p in (str(_HERE), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
import baseline_common as bc

# CONFIG
CASE = "case03"
SEED = 0                   # match run seed
QTY  = "freq"              # "freq" in Hz or "volt" in p.u.
BUS  = None                # None selects the highest-variance bus of QTY, otherwise e.g. "Bus 28"
ZOOM = None                # None plots the full trajectory, otherwise (t0, t1) in seconds from the start
RESULTS = PROJECT_ROOT / "results" / "baselines"
OUT_DIR = RESULTS
BASELINE_VARIANTS = [True, False]   # write both variants, with and without the reconstruction-only baseline
# Reconstruction CSV written by the main pipeline for this case.
OURS_RECON_CSV = PROJECT_ROOT / "results" / "case01_case02_case03_case0102" / "plots" / f"01_reconstruction_{CASE}.csv"
PAIRS = [
    ("baseline_senseiver", "Senseiver", "recon_senseiver", "recon_senseiver",
     "Senseiver-transplant", "transplant_senseiver_ours"),
    ("baseline_deeponet", "DeepONet", "recon_deeponet", "recon_deeponet",
     "DeepONet-transplant", "transplant_deeponet_native"),
]
SPANS = [("Train", 0.00, 0.70, "tab:blue"),
         ("Val",   0.70, 0.85, "tab:orange"),
         ("Test",  0.85, 1.00, "tab:green")]
COL = {"baseline": "tab:brown", "transplant": "tab:purple", "ours": "tab:red"}


def _pipeline_csv(path: Path):
    df = pd.read_csv(path)
    chans = [c[:-len("_ground_truth")] for c in df.columns if c.endswith("_ground_truth")]
    return df, chans


def _pick_bus(df, chans):
    cand = [c for c in chans if f"[{QTY}]" in c] or chans
    if BUS is not None:
        hit = [c for c in cand if c.startswith(BUS + " ") or BUS in c]
        if hit:
            return hit[0]
    v = {c: float(np.std(df[f"{c}_ground_truth"].values)) for c in cand}
    return max(v, key=v.get)


def _ylabel(bus):
    return "f [Hz]" if "[freq]" in bus else "V [pu]"


def _spans(ax, t_max):
    for _, f0, f1, color in SPANS:
        ax.axvspan(f0 * t_max, f1 * t_max, color=color, alpha=0.12, zorder=0)


def _mask(t):
    if ZOOM is None:
        return np.ones_like(t, dtype=bool)
    return (t >= ZOOM[0]) & (t <= ZOOM[1])


def _save(fig, stem, style):
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{stem}_{style}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {OUT_DIR / (stem + '_' + style + '.pdf')} / .png")


def main():
    print("Building prepared data (scaler) ...")
    data = bc.build_prepared_data(seed=SEED)
    scaler = data.scaler
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ours_df = _pipeline_csv(OURS_RECON_CSV)[0] if OURS_RECON_CSV.exists() else None

    for stem, base_lab, recon_dir, recon_pref, tr_lab, tr_dir in PAIRS:
        tr_csv = RESULTS / tr_dir / f"seed{SEED}" / "plots" / f"01_reconstruction_{CASE}.csv"
        npz = RESULTS / recon_dir / f"seed{SEED}" / f"{recon_pref}_{CASE}.npz"
        if not tr_csv.exists() or not npz.exists():
            print(f"  [skip] missing inputs for {stem}"); continue

        df, chans = _pipeline_csv(tr_csv)
        bus = _pick_bus(df, chans)
        bi = chans.index(bus)
        t = df["time"].values - df["time"].values[0]
        t_max = t[-1]
        gt = df[f"{bus}_ground_truth"].values
        series = [(base_lab, "baseline", scaler.inverse_transform(np.load(npz)["pred"])[:, bi]),
                  (tr_lab, "transplant", df[f"{bus}_lf_recon"].values)]
        if ours_df is not None and f"{bus}_lf_recon" in ours_df.columns:
            series.append(("SINDYc-SHRED (ours)", "ours", ours_df[f"{bus}_lf_recon"].values))
        T = min([len(t), len(gt)] + [len(s[2]) for s in series])
        m = _mask(t[:T])

        for include_base in BASELINE_VARIANTS:
            series_use = series if include_base else [z for z in series if z[1] != "baseline"]
            suf = "" if include_base else "_nobase"

            # Style 1: one panel per method, each with a ground-truth reference.
            n = len(series_use)
            fig, axes = plt.subplots(n, 1, figsize=(9.5, 2.0 * n), sharex=True)
            axes = np.atleast_1d(axes)
            for ax, (lab, key, y) in zip(axes, series_use):
                _spans(ax, t_max)
                ax.plot(t[:T][m], gt[:T][m], color="0.45", lw=1.0, alpha=0.9, label="Ground truth", zorder=4)
                ax.plot(t[:T][m], y[:T][m], color=COL[key], lw=1.5, label=lab, zorder=5)
                ax.grid(alpha=0.3)
                ax.ticklabel_format(axis="y", style="plain", useOffset=False)
                ax.tick_params(labelsize=12)
                ax.set_ylabel(_ylabel(bus), fontsize=13)
                ax.set_xlim(t[:T][m][0], t[:T][m][-1])
                ax.text(0.006, 0.985, lab, transform=ax.transAxes, fontsize=9, fontweight="bold",
                        va="top", ha="left", color=COL[key],
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
            axes[-1].set_xlabel("time [s]", fontsize=14)
            axes[0].set_title(f"{bus} — case03 (Test 2, 0.63 Hz)", fontsize=14, fontweight="bold")
            span_handles = [Patch(facecolor=c, alpha=0.12, label=lab) for lab, _, _, c in SPANS]
            fig.legend([plt.Line2D([], [], color="0.45", lw=1.0)] + span_handles,
                       ["Ground truth"] + [lab for lab, *_ in SPANS],
                       loc="upper center", ncol=4, frameon=True, edgecolor="grey",
                       framealpha=0.9, fontsize=10, bbox_to_anchor=(0.5, 1.015))
            fig.tight_layout(rect=[0, 0, 1, 0.93])
            _save(fig, stem, "stacked" + suf)

            # Style 2: the reconstruction error of each method in one panel.
            fig, ax = plt.subplots(figsize=(9.5, 3.4))
            _spans(ax, t_max)
            ax.axhline(0.0, color="black", lw=0.8, alpha=0.6, zorder=3)
            handles = []
            for lab, key, y in series_use:
                h, = ax.plot(t[:T][m], (y[:T] - gt[:T])[m], color=COL[key], lw=1.2, label=lab, zorder=5)
                handles.append(h)
            ax.grid(alpha=0.3)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useOffset=False)
            ax.tick_params(labelsize=12)
            ax.set_xlim(t[:T][m][0], t[:T][m][-1])
            ax.set_xlabel("time [s]", fontsize=14)
            unit = "Hz" if "[freq]" in bus else "pu"
            ax.set_ylabel(f"reconstruction error [{unit}]", fontsize=13)
            ax.set_title(f"{bus} — reconstruction error, case03 (Test 2)", fontsize=13, fontweight="bold")
            span_handles = [Patch(facecolor=c, alpha=0.12, label=lab) for lab, _, _, c in SPANS]
            fig.legend(handles + span_handles,
                       [h.get_label() for h in handles] + [lab for lab, *_ in SPANS],
                       loc="upper center", ncol=3, frameon=True, edgecolor="grey",
                       framealpha=0.9, fontsize=10, bbox_to_anchor=(0.5, 1.02))
            fig.tight_layout(rect=[0, 0, 1, 0.88])
            _save(fig, stem, "residual" + suf)

    print("Done.")


if __name__ == "__main__":
    main()
