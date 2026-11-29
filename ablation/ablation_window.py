"""
Ablation: windowed-rollout window size, with one training run per seed.
The window size affects only the post-training rollout used for dynamics validation, not the latents or the control inference, so this sweep is read against the rollout RMSE.
"""
from ablation_common import run_sweep_trainonce

if __name__ == "__main__":
    run_sweep_trainonce(
        param_name="window",
        swept_field="sindy_window_size",
        values=[20, 30, 40, 50, 60, 70, 80],
        seeds=[0],  # input seed here
    )
