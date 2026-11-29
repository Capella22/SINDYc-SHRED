# SINDYc-SHRED

Code and data for *"Latent-Space Dynamics Discovery with Control for Forced Oscillation Source Localization in Power Systems"*.

## Setup

```bash
pip install -r requirements.txt
```

Run all commands from the repository root. A GPU is used if one is available; otherwise the code is runnable on the CPU.

## Data

IEEE 39-bus simulations at 100 Hz. The forced oscillation starts at t = 10 s; (only the data after onset is plotted in the figures).

| File | Active source | `data/` | `data_2Hz/` |
|---|---|---|---|
| `case01.csv` | Source 3 (Load 04) | 2 Hz, auxiliary | 2 Hz, auxiliary |
| `case02.csv` | Source 2 (Load 16) | 2 Hz, auxiliary | 2 Hz, auxiliary |
| `case03.csv` | Source 1 (Load 28) | 0.60 Hz → **Test 2** | 2 Hz → **Test 1** |
| `case0102.csv` | Sources 2 + 3 (Loads 04 + 16) | 0.60 Hz → **Test 4** | 2 Hz → **Test 3** |

Control channels in the outputs: u0 = Load 04 (Source 3), u1 = Load 16 (Source 2), u2 = Load 28 (Source 1), u3 = Generator 01, u4 = Generator 09.

## Main experiments

```bash
python main_pipeline.py                                                # Tests 2 and 4
python main_pipeline.py --data-dir data_2Hz --output-dir results_2Hz   # Tests 1 and 3
```

The command-line defaults match the paper defaults: latent dimension 17, 15 observed buses, 10 lags, and frequency plus voltage magnitude as measurements. See `python main_pipeline.py --help`. The seed is `seed` in `PipelineConfig` in `main_pipeline.py`.

## Baselines (Appendix D)

```bash
python baselines/run_all_baselines.py
```

This runs DMDc, EDMDc, the Senseiver / FNO / DeepONet reconstruction baselines, and the DeepONet and Senseiver adaptations of SINDYc-SHRED, on `data/`. Outputs go to `results/baselines/<method>/`. In those folders, `transplant_deeponet_native` is DeepONet-ours and `transplant_senseiver_ours` is Senseiver-ours. Seeds are set by `DEFAULT_SEEDS` in `baselines/baseline_common.py`.

## Ablations (Appendix E)

```bash
python ablation/run_all_ablations.py
python ablation/plot_ablation.py results/ablations/<sweep>.csv <parameter>
```

The sweeps run on Test 2 (`data/case03.csv`) and write to `results/ablations/`. Seeds are set by `seeds=` in each `ablation/ablation_*.py`.

## Shallow-water generalization test (Appendix F)

```bash
python generalizability/data_generation.py
python generalizability/SINDYc_shallow_water.py
```

Data goes to `generalizability/data/` and outputs go to `results/generalizability/`.
