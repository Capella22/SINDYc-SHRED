# Supplementary experiments

Baselines (Appendix D), ablations (Appendix E) and the shallow-water generalization test (Appendix F). For the main tests, see the README in the repository root.

## Setup

Install the requirements from the repository root (`pip install -r requirements.txt`), then run all commands below from this folder:

```bash
cd Supplementary
```

A GPU is used if available; otherwise the code is runnable on the CPU.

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
