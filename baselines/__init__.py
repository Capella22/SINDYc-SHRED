"""baselines package: SINDYc-SHRED baseline comparisons.

Modules:
  baseline_common        -- shared data bridge, control-inference metric, IO and resume helpers.
  dmd_baseline           -- DMDc, using PyDMD.
  edmdc_baseline         -- EDMDc, using the PyKoopman DMDc regressor with POD reduction and a polynomial lift.
  run_recon_baselines    -- Senseiver, FNO and DeepONet reconstruction, without control.
  rescore_recon_physical -- re-score the reconstruction baselines in physical units.
  transplant_encoders    -- DeepONet and Senseiver encoder swaps under the SINDYc head.
  run_transplant         -- train and evaluate the transplant ablations.
  run_all_baselines      -- sequential orchestrator, one subprocess per group, with resume.
"""
