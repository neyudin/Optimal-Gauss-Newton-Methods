"""Build the Lean project and check the transitive axioms of its declarations."""

import argparse
from pathlib import Path
import csv
import hashlib
import re
import subprocess
import tempfile

from setup_longtails import UPSTREAM_DIR, UPSTREAM_FILES, install_longtails

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "outputs" / "lean"
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def run(args):
    result = subprocess.run(args, cwd=HERE, encoding="utf-8", stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(result.stdout)
    return result.stdout


def verify_index(rows, paper):
    declarations = {(module, decl.rsplit(".", 1)[-1]) for module, decl, _, _ in rows}
    covered = set()
    with (HERE / "claims.tsv").open(encoding="utf-8", newline="") as fh:
        for entry in csv.DictReader(fh, delimiter="\t"):
            keys = set(entry["tex_labels"].split())
            if covered & keys:
                raise SystemExit(f"Duplicate TeX keys: {covered & keys}")
            covered.update(keys)
            for group in entry["lean_declarations"].split():
                module, names = group.split(":")
                for name in names.split(","):
                    if (module, name) not in declarations:
                        raise SystemExit(f"Index entry missing from Lean: {module}:{name}")
    if paper is not None:
        sources = sorted((paper / "sections").glob("*.tex"))
        if not sources:
            raise SystemExit(f"No TeX section files found under {paper / 'sections'}")
        labels = set()
        for source in sources:
            labels.update(re.findall(r"\\label\{((?:eq|def|ass|alg|ex|lem|rem|thm|cor|prop):[^}]+)\}",
                                     source.read_text(encoding="utf-8")))
        if labels != covered:
            raise SystemExit(f"Index and mathematical TeX labels differ: {labels ^ covered}")
        print(f"Matched all {len(labels)} mathematical labels in the manuscript sources.")
    return len(covered)


def verify(paper):
    install_longtails()
    REPORT.mkdir(parents=True, exist_ok=True)
    top_sources = sorted(HERE.glob("[!.]*.lean"))
    modules = [p.stem for p in top_sources if p.stem != "GaussNewtonJMLR"]
    overlay = HERE / "longtails"
    overlay_sources = sorted(overlay.rglob("[!.]*.lean"))
    modules += sorted(".".join(p.relative_to(overlay).with_suffix("").parts) for p in overlay_sources)
    modules += sorted(".".join(Path(p).with_suffix("").parts) for p in UPSTREAM_FILES)
    entry = (HERE / "GaussNewtonJMLR.lean").read_text(encoding="utf-8")
    imports = set(re.findall(r"^import ([\w.]+)$", entry, re.M))
    if set(modules) != imports:
        raise SystemExit(f"Files missing or unexpected in the entry point: {set(modules) ^ imports}")

    build = run(["lake", "--wfail", "--no-ansi", "build"])
    (REPORT / "lean-build.txt").write_text(run(["lake", "env", "lean", "--version"]) + build,
                                          encoding="utf-8", newline="\n")
    # Module membership, unlike a textual scan for theorem names, also includes private
    # lemmas, generated definitions and declarations in a differently named namespace.
    names = ", ".join('"' + m + '"' for m in modules)
    harness = """import GaussNewtonJMLR
import Lean.Util.CollectAxioms

open Lean in
run_cmd do
  let env ← getEnv
  let localModules : List String := [MODULES]
  for (decl, info) in env.constants.toList do
    let some midx := env.getModuleIdxFor? decl | continue
    let m := env.header.moduleNames[midx.toNat]!.toString
    unless localModules.contains m do continue
    let kind := match info with
      | .thmInfo _ => "theorem"
      | .defnInfo _ => "definition"
      | .opaqueInfo _ => "opaque"
      | .axiomInfo _ => "axiom"
      | _ => "generated"
    let axioms ← collectAxioms decl
    IO.println ("DECL\\t" ++ m ++ "\\t" ++ decl.toString ++ "\\t" ++ kind ++ "\\t" ++
      String.intercalate "," ((axioms.toList.map Name.toString).mergeSort))
""".replace("MODULES", names)
    with tempfile.TemporaryDirectory() as work:
        audit_file = Path(work) / "CheckAxioms.lean"
        audit_file.write_text(harness, encoding="utf-8", newline="\n")
        output = run(["lake", "env", "lean", str(audit_file)])
    rows = []
    for line in output.splitlines():
        if not line.startswith("DECL\t"):
            raise SystemExit(f"Unexpected Lean audit output: {line}")
        _, module, decl, kind, axioms = line.split("\t")
        if (set(axioms.split(",")) - {""}) - ALLOWED or kind == "axiom":
            raise SystemExit(f"Unexpected axiom in {module}: {decl} ({axioms})")
        rows.append((module, decl, kind, axioms))
    if {row[0] for row in rows} != set(modules):
        raise SystemExit("A project module contributed no inspected declarations")
    (REPORT / "lean-axioms.tsv").write_text(
        "module\tdeclaration\tkind\ttransitive_axioms\n" +
        "".join("\t".join(row) + "\n" for row in sorted(rows)), encoding="utf-8", newline="\n")
    count = verify_index(rows, paper)
    tracked = [*top_sources, *overlay_sources, *(UPSTREAM_DIR / p for p in UPSTREAM_FILES),
               *HERE.glob("scripts/[!.]*.lean"), HERE / "lakefile.toml", HERE / "lean-toolchain",
               HERE / "lake-manifest.json", HERE / "claims.tsv", HERE / "verify.py",
               HERE / "setup_longtails.py"]
    (REPORT / "lean-sources.sha256").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(HERE).as_posix()}\n"
        for path in sorted(tracked)), encoding="utf-8", newline="\n")
    objects = [HERE / ".lake" / "build" / "lib" / "lean" /
               (name.replace(".", "/") + ".olean") for name in ["GaussNewtonJMLR", *modules]]
    (REPORT / "lean-objects.sha256").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(HERE).as_posix()}\n"
        for path in sorted(objects)), encoding="utf-8", newline="\n")
    summary = (f"{len(modules)} modules, {len(rows)} declarations, "
               f"{sum(row[2] == 'theorem' for row in rows)} theorem constants, "
               f"{count} indexed labels, standard axioms only.")
    (REPORT / "lean-summary.txt").write_text(summary + "\n", encoding="utf-8", newline="\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", type=Path, help="Check the index against external TeX sources")
    verify(parser.parse_args().paper_dir)
