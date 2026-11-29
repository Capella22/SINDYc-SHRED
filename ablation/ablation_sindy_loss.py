"""
Ablation: SINDYc loss weight used during training.
The weight shapes the latent space from the first epoch, so it changes the trained latents and the control-inference max RMSE.
"""
from ablation_common import run_sweep

if __name__ == "__main__":
    run_sweep(
        param_name="sindy_loss",
        swept_field="sindy_regularization",
        values=[10, 50, 100, 200, 300, 500],
        seeds=[0],  # input seed here
    )
