"""
Plot an ablation results CSV: mean and standard deviation over seeds against the swept parameter.

    python ablation/plot_ablation.py <results_csv> <xparam> [ycols]

ycols is a comma-separated list of y-columns and defaults to case03_ctrlmax; pass case03_rollout for the window ablation.
The swept values and the axis style are set per parameter in PRESETS.
"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# sweep_values: the values swept for this parameter. int_axis: integer ticks. logx: log x-axis. xlabel: axis label.
PRESETS = {
    "lags": dict(
        sweep_values=[5, 10, 15, 20, 25, 30], int_axis=True, logx=False,
        xlabel="lags (encoder history length)"),
    "latent_dim": dict(
        sweep_values=[5, 10, 17, 20, 25, 30], int_axis=True, logx=False,
        xlabel="latent dimension"),
    "n_observed": dict(
        sweep_values=[2, 6, 10, 12, 15, 20], int_axis=True, logx=False,
        xlabel="number of observed buses"),
    "sindy_window_size": dict(
        sweep_values=[20, 30, 40, 50, 60, 70, 80], int_axis=True, logx=False,
        xlabel="SINDy rollout window size"),
    "sindy_posthoc_threshold": dict(
        sweep_values=[0.001, 0.005, 0.01, 0.02, 0.035, 0.05, 0.1], int_axis=False, logx=False,
        xlabel="post-hoc STLSQ threshold"),
    "sindy_regularization": dict(
        sweep_values=[10, 50, 100, 200, 300, 500], int_axis=False, logx=False,
        xlabel=r"SINDy loss weight $\lambda$"),
    "noise_std": dict(
        sweep_values=[0.0, 0.02, 0.05, 0.08, 0.10, 0.125, 0.15], int_axis=False, logx=False,
        xlabel="sensor noise std (normalized units)"),
}

YLABEL = "max RMSE of input signals"


def _fmt(v, int_axis):
    return str(int(round(v))) if int_axis else f"{v:g}"


def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)

    csv_path = Path(sys.argv[1])
    xparam = sys.argv[2]
    ycols = sys.argv[3].split(",") if len(sys.argv) > 3 else ["case03_ctrlmax"]

    p = PRESETS.get(xparam, dict(sweep_values=None, int_axis=False, logx=False, xlabel=xparam))

    df = pd.read_csv(csv_path)
    if "error" in df.columns:
        df = df[df["error"].isna() | (df["error"].astype(str).str.len() == 0)]
    if df.empty:
        print("No successful rows to plot."); return

    all_x = sorted(df[xparam].astype(float).unique())
    if p["sweep_values"] is not None:
        xvals = [x for x in all_x if any(abs(x - k) < 1e-9 for k in p["sweep_values"])]
        missing = [k for k in p["sweep_values"] if not any(abs(x - k) < 1e-9 for x in all_x)]
        if missing:
            print(f"  (note: swept values not found in CSV, skipped: {missing})")
    else:
        xvals = all_x
    if not xvals:
        print("No matching x-values to plot."); return

    fig, ax = plt.subplots(figsize=(7, 5))
    for col in ycols:
        if col not in df.columns:
            print(f"  (skipping missing column: {col})"); continue
        sub = df[df[xparam].astype(float).round(9).isin([round(x, 9) for x in xvals])]
        g = sub.groupby(sub[xparam].astype(float))[col]
        m = g.mean().reindex(xvals)
        s = g.std().reindex(xvals).fillna(0.0)
        ax.plot(xvals, m.values, "o-", lw=2, ms=6, label=col)
        ax.fill_between(xvals, (m - s).values, (m + s).values, alpha=0.2)

        print(f"\n{col}  (mean +/- std over seeds):")
        for x in xvals:
            print(f"  {xparam}={_fmt(x, p['int_axis'])}: {m[x]:.4e} +/- {s[x]:.4e}")

    if p["logx"]:
        ax.set_xscale("log")
    ax.set_xticks(xvals)
    ax.set_xticklabels(
        [_fmt(x, p["int_axis"]) for x in xvals],
        rotation=35,
        ha="right",
    )
    ax.minorticks_off()

    ax.set_xlabel(p["xlabel"], fontsize=12)
    ax.set_ylabel(YLABEL, fontsize=12)
    ax.set_title(f"Ablation: {xparam}", fontsize=13)
    ax.grid(True, alpha=0.3)
    if len(ycols) > 1:
        ax.legend(fontsize=10)
    fig.tight_layout(pad=1.2)

    out_png = csv_path.with_name(csv_path.stem.replace("_results", "") + ".png")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"\nSaved figure: {out_png}")


if __name__ == "__main__":
    main()
