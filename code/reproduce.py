"""Run all five experiments, the illustrations, and the LaTeX table generator."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from experiments.paths import DEFAULT_RUN, ROOT

EXPERIMENTS = ROOT / "code" / "experiments"
SCRIPTS = (
    "make_illustrations.py",
    "exp1_hard_instances.py",
    "exp2_oscillators.py",
    "exp2b_sensitivity.py",
    "exp3_convex.py",
    "exp4_linalg.py",
    "exp5_mlp.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RUN, help="Directory for the run")
    parser.add_argument("--threads", type=int, default=1, help="Threads per BLAS backend (default: 1)")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    output = args.output_dir.resolve()
    env = os.environ.copy()
    env["GNOPT_OUTPUT_DIR"] = str(output)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[name] = str(args.threads)

    for script in SCRIPTS:
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, "-u", str(EXPERIMENTS / script)], env=env, check=True)

    subprocess.run(
        [sys.executable, str(EXPERIMENTS / "make_tables.py"),
         "--data-dir", str(output / "data"), "--output-dir", str(output / "tables")],
        check=True,
    )
    print(f"Saved the CSVs, figures, and tables in {output}.")


if __name__ == "__main__":
    main()
