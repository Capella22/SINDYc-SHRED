"""
Ablation: post-hoc STLSQ threshold, with one training run per seed.
The threshold is applied to the frozen latents after training, so it changes the identified A, B and c without touching the trained model.
"""
from ablation_common import run_sweep_trainonce

if __name__ == "__main__":
    run_sweep_trainonce(
        param_name="sindy_threshold",
        swept_field="sindy_posthoc_threshold",
        values=[0.001, 0.005, 0.01, 0.02, 0.035, 0.05, 0.1],
        seeds=[0],  # input seed here
    )
