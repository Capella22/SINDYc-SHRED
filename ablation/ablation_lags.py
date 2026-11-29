"""
Ablation: encoder lag window.
Metric: case03 control-inference max RMSE.
"""
from ablation_common import run_sweep

if __name__ == "__main__":
    run_sweep(
        param_name="lags",
        swept_field="lags",
        values=[5, 10, 15, 20, 25, 30],
        seeds=[0],  # input seed here
    )
