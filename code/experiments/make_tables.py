"""Generate the manuscript's LaTeX tables from a set of experiment CSVs."""

import argparse
import csv
from pathlib import Path
import statistics as st

from paths import PUBLISHED_DATA, ROOT


def read(data, name):
    with (data / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def write(output, name, lines):
    (output / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("wrote", name)


def sci(x, digits=1):
    x = float(x)
    if x == 0:
        return "$0$"
    e = int(f"{x:e}".split("e")[1])
    m = x / 10 ** e
    return f"${m:.{digits}f}\\cdot10^{{{e}}}$"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PUBLISHED_DATA, help="Input CSV directory")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "tables-published",
                        help="Output directory for LaTeX tables")
    args = parser.parse_args()
    data, output = args.data_dir, args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ experiment 1
    rows = read(data, "exp1_nondegenerate.csv")
    Ts = sorted({int(r["T"]) for r in rows})
    meth = ["three_squares", "norm", "lm", "dgn", "gd"]
    lines = [r"\setlength{\tabcolsep}{4.5pt}\begin{tabular}{@{}rrrrrrrrr@{}}", r"\toprule",
             r"$T$ & $\frac{Lf(x_0)}{\mu}$ & lower bd. & three squares & norm model & LM & damped GN & gradient & $\frac{2Lf(x_0)}{\mu}$\\",
             r"\midrule"]
    for T in Ts:
        sel = {r["method"]: r for r in rows if int(r["T"]) == T}
        x = float(sel["norm"]["Lf0_over_mu"])
        lines.append(f"{T} & {x:.1f} & {T} & " + " & ".join(sel[m]["lin_to_basin"] for m in meth) + f" & {2 * x:.0f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(output, "exp1_nondegenerate.tex", lines)

    rows = read(data, "exp1_stationarity.csv")
    Ts = sorted({int(r["T"]) for r in rows})
    lines = [r"\begin{tabular}{@{}rrrrrr@{}}", r"\toprule",
             r"$T$ & $\frac{L\Delta}{\eps^{2}}$ & lower bound & three squares & norm model & $\frac{2L\Delta}{\eps^{2}}$\\", r"\midrule"]
    for T in Ts:
        sel = {r["method"]: r for r in rows if int(r["T"]) == T}
        x = float(sel["norm"]["Lgap_over_eps2"])
        lines.append(f"{T} & {x:.0f} & {T} & {sel['three_squares']['lin_to_stationarity']} & {sel['norm']['lin_to_stationarity']} & {2 * x:.0f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(output, "exp1_stationarity.tex", lines)

    # ------------------------------------------------------------------ experiment 2
    rows = read(data, "exp2_oscillators.csv")
    meth = ["three_squares", "norm", "lm", "minpack_lm", "dgn", "gd"]
    for prob, fname in (("chebyshev", "exp2_chebyshev.tex"), ("trig", "exp2_trig.tex")):
        ns = sorted({int(r["n"]) for r in rows if r["problem"] == prob})
        lines = [r"\begin{tabular}{@{}rrrrrrr@{}}", r"\toprule",
                 r"$n$ & three squares & norm model & LM & MINPACK & damped GN & gradient\\", r"\midrule"]
        for n in ns:
            sel = {r["method"]: r for r in rows if r["problem"] == prob and int(r["n"]) == n}
            cells = []
            for m in meth:
                r = sel.get(m)
                if r is None:
                    cells.append("")
                elif r["solved"] == "1":
                    cells.append(r["linearizations"])
                else:
                    cells.append(f"fail ({float(r['f_final']):.2g})")
            lines.append(f"{n} & " + " & ".join(cells) + r"\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        write(output, fname, lines)

    # ------------------------------------------------------------------ experiment 3
    rows = read(data, "exp3_chebyshev.csv")
    ks = sorted({float(r["kappa"]) for r in rows})
    meth = ["norm", "agn", "agn_restart", "norm_adaptive", "agn_restart_adaptive"]
    lines = [r"\begin{tabular}{@{}rrrrrrrrr@{}}", r"\toprule",
             r" & & & \multicolumn{3}{c}{constant $L$} & \multicolumn{2}{c}{backtracking} & \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
             r"$\kappa$ & $\sqrt{\frac{L\delta_0}{\gamma^{2}}}$ & lower bound & GN & Alg.~\ref{alg:agn} & Alg.~\ref{alg:restart} & GN & Alg.~\ref{alg:restart} & Alg.~\ref{alg:restart} to $10^{-9}$\\",
             r"\midrule"]
    for kap in ks:
        sel = {r["method"]: r for r in rows if float(r["kappa"]) == kap}
        r0 = sel["norm"]
        lines.append(f"{kap:.0f} & {float(r0['sqrt_Ldelta0_over_gamma2']):.1f} & {int(r0['k_lower']) + 1} & "
                     + " & ".join(sel[m]["lin_to_f0_over_7"] for m in meth) + f" & {sel['agn_restart']['lin_to_1e_9']}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(output, "exp3_chebyshev.tex", lines)

    # ------------------------------------------------------------------ experiment 4
    rows = read(data, "exp4_shifted_solves.csv")
    lines = [r"\begin{tabular}{@{}rrrr@{}}", r"\toprule",
             r"shifts & Cholesky at every shift & one tridiagonalization & one SVD\\", r"\midrule"]
    for r in rows:
        lines.append(f"{r['shifts']} & {float(r['cholesky_each_s']):.3f} & {float(r['tridiagonal_once_s']):.3f} & {float(r['svd_once_s']):.3f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(output, "exp4_shifts.tex", lines)

    rows = read(data, "exp4_krylov.csv")
    lines = [r"\begin{tabular}{@{}rrrr@{}}", r"\toprule",
             r"shift $\lambda$ & $\sqrt\kappa$ & products to relative error $10^{-6}$ & conjugate gradient bound\\", r"\midrule"]
    for r in rows:
        p = int(r["products_to_1e_6"])
        lines.append(f"{sci(r['shift'], 0)} & {float(r['sqrt_kappa']):.0f} & {'not reached in 600' if p < 0 else p} & {r['chebyshev_bound_products']}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(output, "exp4_krylov.tex", lines)

    rows = read(data, "exp4_sketching.csv")
    lines = [r"\begin{tabular}{@{}rrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{LSQR} & \multicolumn{3}{c}{sketch-preconditioned LSQR}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"$\lambda/\norm{J}^{2}$ & iterations & seconds & error & iterations & seconds & error\\", r"\midrule"]
    for r in rows:
        rel = float(r["shift_rel"])
        it = int(r["lsqr_iters"])
        lines.append(f"{'$0$' if rel == 0 else sci(rel, 0)} & {'5000 (limit)' if it >= 5000 else it} & {float(r['lsqr_seconds']):.2f} & {sci(r['lsqr_err'])} & "
                     f"{r['sketched_iters']} & {float(r['sketched_seconds']):.2f} & {sci(r['sketched_err'])}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(output, "exp4_sketching.tex", lines)
    r = rows[0]
    ra = read(data, "exp4_shifted_solves.csv")
    ns = [float(q["shifts"]) for q in ra]; ch = [float(q["cholesky_each_s"]) for q in ra]
    tri = st.median(float(q["tridiagonal_once_s"]) for q in ra); svd_t = st.median(float(q["svd_once_s"]) for q in ra)
    slope = (ch[-1] - ch[0]) / (ns[-1] - ns[0])          # seconds per additional Cholesky factorization
    be_tri = 1 + (tri - ch[0]) / slope; be_svd = 1 + (svd_t - ch[0]) / slope
    with (output / "exp4_setup_times.tex").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"\\newcommand{{\\SketchSetupSeconds}}{{{float(r['sketch_setup_seconds']):.2f}}}\n"
                 f"\\newcommand{{\\DenseSvdSeconds}}{{{float(r['dense_svd_seconds']):.2f}}}\n"
                 f"\\newcommand{{\\CholOneSeconds}}{{{ch[0]:.3f}}}\n"
                 f"\\newcommand{{\\CholMaxSeconds}}{{{ch[-1]:.2f}}}\n"
                 f"\\newcommand{{\\TridiagSeconds}}{{{tri:.2f}}}\n"
                 f"\\newcommand{{\\SvdSeconds}}{{{svd_t:.2f}}}\n"
                 f"\\newcommand{{\\BreakEvenTridiag}}{{{round(be_tri):d}}}\n"
                 f"\\newcommand{{\\BreakEvenSvd}}{{{round(be_svd):d}}}\n")

    # ------------------------------------------------------------------ experiment 5
    rows = read(data, "exp5_mlp.csv")
    names = {"three_squares": "three squares (Alg.~\\ref{alg:ts})", "norm": "norm model (Alg.~\\ref{alg:norm})",
             "lm": "Levenberg--Marquardt", "adam": "Adam"}
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"model & method & median & worst & oracle calls & seconds\\", r"\midrule"]
    for reg, label in (("under", "49 parameters"), ("over", "577 parameters")):
        for m in ("three_squares", "norm", "lm", "adam"):
            sel = [r for r in rows if r["regime"] == reg and r["method"] == m]
            rms = [float(r["rms_final"]) for r in sel]
            calls = [int(r["oracle_calls"]) for r in sel]
            secs = [float(r["seconds"]) for r in sel]
            fmt = (lambda v: f"{v:.3f}") if reg == "under" else (lambda v: sci(v))
            calls_s = f"{min(calls)}" if min(calls) == max(calls) else f"{min(calls)}--{max(calls)}"
            lines.append(f"{label if m == 'three_squares' else ''} & {names[m]} & {fmt(st.median(rms))} & {fmt(max(rms))} & {calls_s} & {st.median(secs):.1f}\\\\")
        if reg == "under":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(output, "exp5_mlp.tex", lines)

    # ------------------------------------------------------------------ experiment 2, sensitivity to L_0
    rows = read(data, "exp2_L0_sensitivity.csv")
    cases = []
    for r in rows:
        key = (r["problem"], int(r["n"]))
        if key not in cases:
            cases.append(key)
    L0s = sorted({float(r["L0"]) for r in rows})
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"system & method & $L_0=10^{-6}$ & $L_0=10^{-3}$ & $L_0=1$ & $L_0=10^{3}$\\", r"\midrule"]
    pname = {"chebyshev": "Chebyshev", "trig": "trigonometric"}
    mname = {"three_squares": "three squares", "norm": "norm model"}
    for prob, n in cases:
        for m in ("three_squares", "norm"):
            cells = []
            for L0 in L0s:
                r = [q for q in rows if q["problem"] == prob and int(q["n"]) == n and q["method"] == m and float(q["L0"]) == L0][0]
                cells.append(r["linearizations"] if r["solved"] == "1" else f"fail ({float(r['f_final']):.2f})")
            lines.append(f"{pname[prob] + ', $n=' + str(n) + '$' if m == 'three_squares' else ''} & {mname[m]} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(output, "exp2_sensitivity.tex", lines)

    # extra residual evaluations (backtracking), experiment 2, Chebyshev
    rows = read(data, "exp2_oscillators.csv")
    sel = [r for r in rows if r["problem"] == "chebyshev" and r["method"] in ("three_squares", "norm") and r["solved"] == "1"]
    ratio = max(int(r["extra_residuals"]) / int(r["linearizations"]) for r in sel)
    with (output / "exp2_ratio.tex").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"\\newcommand{{\\MaxResidualRatio}}{{{ratio:.2f}}}\n")
    print("max extra residual evaluations per linearization:", ratio)


if __name__ == "__main__":
    main()
