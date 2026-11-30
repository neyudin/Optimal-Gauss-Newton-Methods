"""Experiment 2 (supplement): sensitivity of Algorithms 1 and 2 to the initial estimate L_0
on the two oscillators (same starting points as in exp2_oscillators.py)."""
import sys, os, csv
from paths import output_path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from gnopt import methods, problems

OUT = output_path("data")
TOL, CAP = 1e-10, 40000
rows = []
for kind, n in (("chebyshev", 6), ("chebyshev", 8), ("trig", 10), ("trig", 20), ("trig", 40)):
    P = problems.Oscillator(n, kind)
    rng = np.random.default_rng(100 + n)
    x0 = P.x0 + 0.05 * rng.standard_normal(n)
    for L0 in (1e-6, 1e-3, 1.0, 1e3):
        for model in ("three_squares", "norm"):
            H = methods.gauss_newton(P, x0, model, L0=L0, tol=TOL, max_iter=CAP)
            last = H.rows[-1]
            rows.append(dict(problem=kind, n=n, method=model, L0=L0, linearizations=int(last["n_lin"]),
                             extra_residuals=int(last["n_res"]), f_final=last["f"], solved=int(last["f"] <= TOL)))
            print(kind, n, model, L0, int(last["n_lin"]), f"{last['f']:.2e}", flush=True)
with open(os.path.join(OUT, "exp2_L0_sensitivity.csv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("done")
