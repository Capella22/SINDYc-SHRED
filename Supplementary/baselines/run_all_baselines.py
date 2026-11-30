"""
Runs the baseline groups sequentially, each in its own subprocess so that a failure in one does not stop the others.
Each group resumes from its own CSV.
"""
import subprocess, sys, time
from pathlib import Path

# (script, description). Each script resumes from its own results CSV.
SCRIPTS = [
    ("dmd_baseline.py",        "DMDc, PyDMD"),
    ("run_recon_baselines.py", "Reconstruction baselines (Senseiver / FNO / DeepONet)"),
    ("run_transplant.py",      "Encoder transplants (DeepONet and Senseiver)"),
    ("rescore_recon_physical.py", "Re-score recon baselines in physical units"),
    ("edmdc_baseline.py",      "EDMDc, PyKoopman with POD reduction and a polynomial lift"),
]


def main():
    here = Path(__file__).resolve().parent
    t_all = time.time()
    for script, desc in SCRIPTS:
        path = here / script
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n{'#' * 78}\n# RUN {script}   {stamp}\n#     {desc}\n{'#' * 78}", flush=True)
        if not path.exists():
            print(f"  (missing {script}; skipping)", flush=True)
            continue
        t0 = time.time()
        try:
            subprocess.run([sys.executable, str(path)], cwd=str(here), check=False)
        except Exception as e:
            print(f"  orchestrator caught: {type(e).__name__}: {e}", flush=True)
        print(f"# DONE {script} in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nALL BASELINES ATTEMPTED in {(time.time() - t_all) / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
