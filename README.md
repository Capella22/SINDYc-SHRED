# SINDYc-SHRED

Code and data for *"Latent-Space Dynamics Discovery with Control for Forced Oscillation Source Localization in Power Systems"*.

There are five independent scripts, one per test. They share the same model and hyperparameters. Tests 1–4 train on all four cases (case01, case02, case03, case0102); Test 4b holds out case0102. What differs between tests is the dataset and the case used for evaluation.

| Folder | Script | Data | Forcing | Evaluated case |
|---|---|---|---|---|
| `Test1_2Hz_case03` | `run_test1.py` | `Data/2Hz` | 2 Hz (non-resonant) | case03 (Load 28) |
| `Test2_Resonance_case03` | `run_test2.py` | `Data/Resonance` | 0.63 Hz (near-resonant) | case03 (Load 28) |
| `Test3_2Hz_case0102` | `run_test3.py` | `Data/2Hz` | 2 Hz (non-resonant) | case0102 (Load 04 + Load 16) |
| `Test4_Resonance_case0102` | `run_test4.py` | `Data/Resonance` | 0.63 Hz (near-resonant) | case0102 (Load 04 + Load 16) |
| `Test4b_Resonance_case0102_heldout` | `run_test4b.py` | `Data/Resonance` | 0.63 Hz (near-resonant) | case0102, **held-out**: trained on case01–03 only |

Test 4b is the same as Test 4, except that entire case0102 trajectory is excluded from training. It is evaluated on the same last-15% window as Test 4, and also on the full trajectory.

## Run

```bash
pip install -r requirements.txt
python Test1_2Hz_case03/run_test1.py
```

The other tests run the same way. Each script finds the data through `DATA_DIR`, which is set at the top of the file.

## Output

The terminal prints the following for the evaluated case, over the last 15% of the trajectory:

- **Inputs u(t)**: for each of the 5 channels (Load 04, Load 16, Load 28, G 01, G 09), the RMSE, the correlation and the RMS amplitude, plus the maximum RMSE over the 5 channels. Inputs are relative deviations from steady state, (P − P_ss)/|P_ss|.
- **States after the decoder**: the f RMSE in mHz and the V RMSE in p.u. over all 39 buses. These are given for two outputs:
  - the SHRED reconstruction (sensors → encoder → decoder);
  - the decoded SINDYc windowed rollout.

Each script runs the whole pipeline once for each seed in `SEEDS`. It then prints a summary table over the seeds with the mean and std.

## Supplementary experiments

Baselines, ablations and the shallow-water generalization test are in `Supplementary/`; see `Supplementary/README.md`.
