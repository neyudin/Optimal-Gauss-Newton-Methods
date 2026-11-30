"""Check the oscillator and network models and the original-run summaries in Section 8."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from gnopt import methods, problems


def read_rows(filename):
    with (ROOT / "data" / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def oscillator_checks():
    for kind in ("chebyshev", "trig"):
        p = problems.Oscillator(10, kind)
        root = np.ones(10)
        g = p.J(p.x0).T @ p.F(p.x0)
        np.testing.assert_array_equal(g, np.r_[-2., np.zeros(9)])
        np.testing.assert_array_equal(p.F(root), np.zeros(10))
        run = methods.gradient_method(p, p.x0, max_iter=1)
        assert run.rows[-1]["lam"] == 1 and run.rows[-1]["n_res"] == 1
        np.testing.assert_array_equal(run.x, root)
        if kind == "chebyshev":
            smallest = np.linalg.svd(p.J(root), compute_uv=False)[-1]
            assert 3.55e-6 < smallest < 3.65e-6
            print(f"Chebyshev, n=10: smallest root singular value {smallest:.8e}.")
    print("Both unperturbed systems: the gradient step halves 2 to 1 and reaches the root.")

    rows = read_rows("exp2_oscillators.csv")
    keys = ("three_squares", "lm", "minpack_lm")
    counts = {(int(r["n"]), r["method"]): int(r["linearizations"])
              for r in rows if r["problem"] == "chebyshev"}
    factors = [(counts[10, k] / counts[4, k]) ** (1/6) for k in keys]
    print("Chebyshev, per-dimension count growth:", [round(x, 2) for x in factors])
    assert [round(x, 2) for x in factors] == [2.69, 2.52, 2.78]
    assert all(counts[n, proposed] < 2 * counts[n, reference]
               for n in range(4, 11) for proposed in ("three_squares", "norm")
               for reference in ("lm", "minpack_lm"))
    sens = read_rows("exp2_L0_sensitivity.csv")
    samples = [[int(r["linearizations"]) for r in sens
                if r["problem"] == "chebyshev" and int(r["n"]) == n and r["method"] == k]
               for n in (6, 8) for k in ("three_squares", "norm")]
    largest = max(max(sample) / min(sample) for sample in samples)
    assert largest == 356 / 336
    print(f"Chebyshev, largest count ratio over four initial estimates: {largest:.6f}.")
    stalled = [r for r in rows if r["problem"] == "trig" and int(r["n"]) in (20, 40)
               and r["method"] in ("three_squares", "norm")]
    assert len(stalled) == 4
    assert all(1.650 < float(r["f_final"]) < 1.652 and
               1.5e-6 <= float(r["grad_norm"]) <= 8.4e-6 and float(r["smin"]) < 1e-7
               for r in stalled)


def network_checks():
    rng = np.random.default_rng(2026)
    features = rng.normal(size=(13, 10))
    response = rng.normal(size=13)
    for width, count in ((4, 49), (48, 577)):
        model = problems.MLPLeastSquares(features, response, width)
        assert model.n == count
        direction = rng.normal(size=count)
        analytic = model.J(model.x0) @ direction
        step = 1e-20
        complex_step = model.F(model.x0 + 1j * step * direction).imag / step
        np.testing.assert_allclose(analytic, complex_step, atol=5e-14, rtol=5e-13)
    print("Network: analytic Jacobians agree with complex-step directional derivatives at both widths.")

    rows = read_rows("exp5_mlp.csv")
    def rms(regime, adam):
        return [float(r["rms_final"]) for r in rows if r["regime"] == regime and
                ((r["method"] == "adam") == adam)]
    narrow = rms("under", False) + rms("under", True)
    wide = rms("over", False)
    adam = rms("over", True)
    assert [round(min(narrow), 3), round(max(narrow), 3)] == [0.572, 0.618]
    assert [f"{x:.1e}" for x in (min(wide), max(wide), min(adam), max(adam))] == [
        "1.6e-15", "1.1e-12", "9.9e-06", "7.8e-04"]
    assert all(float(r["rms_final"]) * np.sqrt(int(r["residuals"])) <= 1e-10
               and 23 <= int(r["oracle_calls"]) <= 32 for r in rows
               if r["regime"] == "over" and r["method"] != "adam")
    print(f"Final RMS over all seeds: narrow [{min(narrow):.3f}, {max(narrow):.3f}], "
          f"wide GN [{min(wide):.2e}, {max(wide):.2e}], wide Adam [{min(adam):.2e}, {max(adam):.2e}].")


if __name__ == "__main__":
    oscillator_checks()
    network_checks()
