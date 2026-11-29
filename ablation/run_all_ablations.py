"""
Runs the ablation sweeps sequentially, each in its own subprocess so that a failure in one does not stop the others.
Each sweep resumes from its own CSV.
"""
import subprocess, sys, time
from pathlib import Path

SCRIPTS = [
    "ablation_noise.py",            # train once
    "ablation_sindy_threshold.py",  # train once
    "ablation_window.py",           # train once
    "ablation_lags.py",             # full retrain
    "ablation_latent.py",           # full retrain
    "ablation_nobs.py",             # full retrain
    "ablation_sindy_loss.py",       # full retrain
]

def main():
    here = Path(__file__).resolve().parent
    t_all = time.time()
    for s in SCRIPTS:
        path = here / s
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n{'#' * 72}\n# RUN {s}    {stamp}\n{'#' * 72}", flush=True)
        if not path.exists():
            print(f"  (missing {s}; skipping)", flush=True); continue
        t0 = time.time()
        try:
            subprocess.run([sys.executable, str(path)], cwd=str(here), check=False)
        except Exception as e:
            print(f"  orchestrator caught: {type(e).__name__}: {e}", flush=True)
        print(f"# DONE {s} in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nALL ABLATIONS ATTEMPTED in {(time.time() - t_all) / 60:.1f} min.", flush=True)

if __name__ == "__main__":
    main()
