# Optimal Gauss-Newton Methods

[![arXiv:2612.00355](https://img.shields.io/badge/arXiv-2612.00355-b31b1b)](https://arxiv.org/abs/2612.00355)

This repository accompanies *Optimal Gauss-Newton Methods: Lower Complexity Bounds and Matching Algorithms for Nonlinear Systems* by Nikita Yudin and Alexander Gasnikov. Section 8 and Appendix F describe the experiments. Appendix G explains the scope of the formal verification.

## Reproduce the experiments

Install Git and 64-bit Python 3.13. On Linux, use your distribution's Python 3.13 and `venv` packages if available. With uv, use `uv venv --python 3.13 --seed .venv` in place of the first command below. The pinned packages match the repeat run in Appendix F. [Git installation](https://git-scm.com/install/), [Python downloads](https://www.python.org/downloads/), [Python installation with uv](https://docs.astral.sh/uv/guides/install-python/), [package versions](code/requirements.txt).

Run these commands from the repository root.

**Linux and macOS**

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r code/requirements.txt
.venv/bin/python code/reproduce.py
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code/requirements.txt
.\.venv\Scripts\python.exe code/reproduce.py
```

The runner executes all five experiments, including the sensitivity study in Experiment 2. It also generates the scalar example and the two illustrations. The run writes 12 CSV files, seven figures in both PDF and PNG formats, and 12 LaTeX table files under `outputs/reproduction/`. Use `--output-dir PATH` to save a run elsewhere.

The experiment scripts are in `code/experiments/`. They fix the random seeds and use the methods and test problems in `code/gnopt/`. Experiment 5 loads the diabetes dataset bundled with scikit-learn.

By default, the runner limits BLAS and OpenMP to one thread. Use `--threads N` to change the thread count. Hardware and numerical libraries affect wall times and can change iteration counts or final residuals when the problems are ill-conditioned.

## Regenerate the tables from the archived measurements

The CSV files in `data/` record the original Intel Xeon run. The files in `audit/current/reproduction/data/` record the repeat on an Apple M2 Max. To regenerate the two sets of tables without rerunning the experiments, run the following commands. Here and in the Python commands below, use the interpreter from the virtual environment shown above.

```sh
python code/experiments/make_tables.py --data-dir data --output-dir outputs/tables-published
python code/experiments/make_tables.py --data-dir audit/current/reproduction/data --output-dir outputs/tables-repeat
```

The LaTeX table fragments use the macros and cross-references in the manuscript. To typeset them with your copy of the manuscript, place the fragments in its `tables/` directory and the generated PDFs in its `figures/` directory.

## Run the numerical checks

```sh
python code/verify/check_chain.py
python code/verify/check_rates.py
python code/verify/check_convex.py
python code/verify/check_kernels.py
python code/verify/check_complexity.py
python code/verify/check_experiment_models.py
```

These checks evaluate the chain constructions, convergence inequalities, and linear algebra on test instances. The experiment-model script also checks the original-run summaries reported in the paper.

To check the generated files, install Poppler and put its command-line tools on `PATH`. On Debian or Ubuntu, install `poppler-utils`. On macOS with Homebrew, run `brew install poppler`. On Windows, you can run this check in WSL using the Ubuntu package.

```sh
python code/verify/verify_artifacts.py --run-dir outputs/reproduction
```

The artifact check compares the CSV schemas with the archived ones, regenerates the LaTeX tables from the new CSVs, and verifies the PDF and PNG figures. It records file hashes in `artifact-sources.sha256` in the run directory. With `--paper-dir PATH` or `--repeat-dir PATH`, it also checks the tables and figures in a separate copy of the manuscript or the repeat run.

## Verify the Lean 4 proofs

Install Elan with the Lean 4 extension for VS Code or follow the manual instructions for your operating system. Elan installs both Lean and Lake. For the command-line setup on Linux or macOS, run the following and reopen your terminal. [Lean installation guide](https://lean-lang.org/install/), [manual installation](https://lean-lang.org/install/manual/).

```sh
curl -fsSL https://elan.lean-lang.org/elan-init.sh | sh -s -- --default-toolchain none
```

For the command-line setup in Windows PowerShell with Git and `curl.exe` installed, run the following and open a new PowerShell window.

```powershell
$elanInstaller = Join-Path $env:TEMP "elan-init.ps1"
curl.exe -fL https://elan.lean-lang.org/elan-init.ps1 -o $elanInstaller
powershell -NoProfile -ExecutionPolicy Bypass -File $elanInstaller
```

The pinned Lean release has binaries for x86-64 and ARM64 Linux and macOS and for x86-64 Windows. For Windows on ARM, use WSL 2. To set it up, run `wsl --install` in an administrator PowerShell window and restart Windows. Set up the checkout in the Linux home directory and use the Linux commands from there. [Lean release assets](https://github.com/leanprover/lean4/releases/tag/v4.35.0-rc2), [WSL installation](https://learn.microsoft.com/en-us/windows/wsl/install).

With `git`, `curl`, and the Elan commands on `PATH`, run the following from the repository root. Use `python3.13` on Linux or macOS or `py -3.13` on Windows for the Python commands, unless the virtual environment is active.

```sh
cd lean
elan toolchain install leanprover/lean4:v4.35.0-rc2
lean --version
lake --version
python setup_longtails.py
lake exe cache get
lake build
python verify.py
```

`setup_longtails.py` installs the four upstream LongTails modules used by the proofs. It fetches them at commit `2154f61c04612a198e4d162f253d795e3c8ab18a` and checks their SHA-256 hashes. The paper's LongTails extensions live in `lean/longtails/`. Lake uses `lean/lean-toolchain` and `lean/lake-manifest.json` to select Lean, mathlib, and the transitive dependencies. [LongTails source](https://github.com/k3nfalt/longtails/tree/2154f61c04612a198e4d162f253d795e3c8ab18a).

The first run needs network access. Allow about 15 GB of free disk space for the toolchain, dependencies, and caches. If the mathlib cache is unavailable, run `lake build` to compile the dependencies from source. Install Node.js with npm on `PATH` if Lake needs to rebuild the ProofWidgets JavaScript assets. [Node.js downloads](https://nodejs.org/en/download), [pinned ProofWidgets build configuration](https://github.com/leanprover-community/ProofWidgets4/blob/4c70ac059693669e5756e32a7a94b57ee1e99dc5/lakefile.lean).

`verify.py` checks the declaration index and confirms that the proofs depend only on the standard Lean axioms. It writes its reports under `outputs/lean/`. The Lean project guide maps results to modules and gives the command for checking labels against a copy of the manuscript. [Declaration index](lean/claims.tsv), [Lean project guide](lean/README.md).

To replay the project and its imports in a fresh kernel environment, run the following from `lean/`. The replay also checks the imported mathlib declarations and can take tens of minutes.

```sh
lake env leanchecker --fresh --verbose GaussNewtonJMLR
```

## Set up ToughAIPaperReviewer

ToughAIPaperReviewer is a set of review instructions. To install the version cited in Appendix G, clone it into a sibling directory and check out its pinned revision. These Git commands work on Linux, macOS, and Windows.

```sh
git clone https://github.com/iamalexkorotin/ToughAIPaperReviewer.git ../ToughAIPaperReviewer
git -C ../ToughAIPaperReviewer checkout --detach 04adaedb1e4279763af529e9054e1eceb86c35c0
```

Use an agent system with web access and the ability to launch subagents. Give it the paper PDF and point it to `meta_agent.md` in the reviewer checkout, with the accompanying `agents/` and `rules/` directories accessible. Provide the manuscript sources, code, and data if the review requires them. Choose a report directory outside this repository. [ToughAIPaperReviewer instructions](https://github.com/iamalexkorotin/ToughAIPaperReviewer/blob/04adaedb1e4279763af529e9054e1eceb86c35c0/README.md).

## Citation

If you use the code, data, or proofs in this repository, please cite the preprint.

```bibtex
@misc{yudin2026optimalgaussnewtonmethodslower,
  author = {Yudin, Nikita and Gasnikov, Alexander},
  title = {Optimal {Gauss-Newton} Methods: Lower Complexity Bounds and Matching Algorithms for Nonlinear Systems},
  year = {2026},
  eprint = {2612.00355},
  archivePrefix = {arXiv},
  primaryClass = {math.OC},
  howpublished = {arXiv:2612.00355 [math.OC]},
  url = {https://arxiv.org/abs/2612.00355},
}
```
