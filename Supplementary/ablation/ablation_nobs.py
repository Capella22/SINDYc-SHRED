"""
Ablation: number of observed PMU buses.
Metric: case03 control-inference max RMSE.
Each observed bus contributes two sensor channels, frequency and voltage magnitude, so the encoder input width is 2 * n_observed while the reconstructed state stays at 78.
"""
from ablation_common import run_sweep

if __name__ == "__main__":
    run_sweep(
        param_name="nobs",
        swept_field="n_observed",
        values=[2, 6, 10, 12, 15, 20],
        seeds=[0],  # input seed here
    )
