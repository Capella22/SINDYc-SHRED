"""
Ablation: sensor measurement noise, with one training run per seed.
Training is on clean data, and at evaluation time zero-mean Gaussian noise of standard deviation noise_std is added to the scaled sensor windows while the control inputs and the ground-truth forcing stay clean.
noise_std is in the model's MinMax [0, 1] units, that is, a fraction of each channel's observed range.
Requires PipelineConfig.noise_std and the evaluation-time noise block in the main pipeline.
"""
from ablation_common import run_sweep_trainonce

if __name__ == "__main__":
    run_sweep_trainonce(
        param_name="noise",
        swept_field="noise_std",
        values=[0.0, 0.02, 0.05, 0.08, 0.10, 0.125, 0.15],
        seeds=[0],  # input seed here
    )
