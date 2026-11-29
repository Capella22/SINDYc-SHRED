"""
Ablation: latent dimension.
Metric: case03 control-inference max RMSE.
"""
from ablation_common import run_sweep

if __name__ == "__main__":
    run_sweep(
        param_name="latent",
        swept_field="latent_dim",
        values=[5, 10, 17, 20, 25, 30],
        seeds=[0],  # input seed here
    )
