"""Check a reproduced set of CSVs, LaTeX tables, and vector figures."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unicodedata

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PUBLISHED_DATA = ROOT / "data"
REPEAT_DATA = ROOT / "audit" / "current" / "reproduction" / "data"
FIGURES = {
    "fig_chain", "fig_models", "exp1_hard_instances", "exp2_oscillators",
    "exp3_convex", "exp4_linalg", "exp5_mlp",
}


def run(*args):
    env = dict(os.environ, LC_ALL="C")
    return subprocess.run(args, check=True, stdout=subprocess.PIPE, encoding="utf-8", env=env).stdout


def check_csvs(data):
    actual = {p.name for p in data.glob("*.csv")}
    expected = {p.name for p in PUBLISHED_DATA.glob("*.csv")}
    if len(expected) != 12 or actual != expected:
        raise ValueError(f"Unexpected CSV inventory in {data}: {sorted(actual ^ expected)}")
    for name in sorted(expected):
        with (PUBLISHED_DATA / name).open(encoding="utf-8", newline="") as source:
            header = next(csv.reader(source))
        with (data / name).open(encoding="utf-8", newline="") as source:
            rows = csv.reader(source)
            if next(rows, None) != header or not any(rows):
                raise ValueError(f"Missing or incompatible data in {data / name}")


def check_tables(data, tables):
    with TemporaryDirectory() as tmp:
        rebuilt = Path(tmp)
        run(sys.executable, ROOT / "code" / "experiments" / "make_tables.py",
            "--data-dir", data, "--output-dir", rebuilt)
        names = {p.name for p in rebuilt.glob("*.tex")}
        actual = {p.name for p in tables.glob("*.tex")}
        if len(names) != 12 or names != actual:
            raise ValueError(f"Unexpected LaTeX table inventory in {tables}: {sorted(names ^ actual)}")
        for name in sorted(names):
            if (tables / name).read_text(encoding="utf-8") != (rebuilt / name).read_text(encoding="utf-8"):
                raise ValueError(f"Table differs from the one regenerated from {data}: {tables / name}")


def check_figures(directory, generated=False):
    if {p.stem for p in directory.glob("*.pdf")} != FIGURES:
        raise ValueError(f"Expected seven PDF figures in {directory}")
    if generated and {p.stem for p in directory.glob("*.png")} != FIGURES:
        raise ValueError(f"Expected seven PNG figures in {directory}")
    for name in sorted(FIGURES):
        figure = directory / (name + ".pdf")
        if re.search(r"^\s*\d+\s+\d+\s+", run("pdfimages", "-list", figure), re.M):
            raise ValueError(f"Unexpected raster image in {figure}")
        if not re.search(r"^Pages:\s+1\s*$", run("pdfinfo", figure), re.M):
            raise ValueError(f"Expected one page in {figure}")
        if generated:
            check_text(run("pdftotext", "-enc", "UTF-8", "-layout", "-nopgbrk", figure, "-"), figure)
            with Image.open(directory / (name + ".png"), formats=["PNG"]) as figure_png:
                figure_png.verify()


def check_text(text, source, allow_font_codes=False):
    forbidden = {"Cf"} if allow_font_codes else {"Cc", "Cf"}
    for character in text:
        if character in "\u037e\ufffd" or (
            character not in "\t\n\r" and unicodedata.category(character) in forbidden
        ):
            raise ValueError(f"Unexpected U+{ord(character):04X} in {source}")


def check_sources():
    sources = [ROOT / "README.md"]
    for directory in (ROOT / "code", ROOT / "lean", PUBLISHED_DATA, REPEAT_DATA):
        for parent, dirs, names in os.walk(directory):
            dirs[:] = [name for name in dirs if not name.startswith(".") and name != "__pycache__"]
            for name in names:
                if name.startswith("."):
                    continue
                path = Path(parent) / name
                if name == "lean-toolchain" or path.suffix in {
                    ".lean", ".md", ".py", ".toml", ".json", ".csv", ".tsv", ".txt",
                }:
                    sources.append(path)
    for path in sources:
        check_text(path.read_text(encoding="utf-8"), path)
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "outputs" / "reproduction",
                        help="Directory containing the new data, tables, and figures")
    parser.add_argument("--paper-dir", type=Path, help="Also check the external manuscript and its assets")
    parser.add_argument("--repeat-dir", type=Path, help="Also check the archived repeat tables and figures")
    args = parser.parse_args()
    for tool in ("pdfinfo", "pdfimages", "pdftotext"):
        if shutil.which(tool) is None:
            parser.error(f"Install Poppler and make {tool} available on PATH")

    check_csvs(REPEAT_DATA)
    check_csvs(args.run_dir / "data")
    check_tables(args.run_dir / "data", args.run_dir / "tables")
    check_figures(args.run_dir / "figures", generated=True)
    sources = check_sources()
    print("Checked 12 CSVs, 12 LaTeX tables, seven vector PDFs, seven PNGs, and source text.")

    if args.paper_dir:
        check_tables(PUBLISHED_DATA, args.paper_dir / "tables")
        check_figures(args.paper_dir / "figures")
        paper = args.paper_dir / "main.pdf"
        pdf_text = run("pdftotext", "-enc", "UTF-8", "-layout", "-nopgbrk", paper, "-")
        # Poppler emits control codes for some glyphs in the manuscript's TeX fonts.
        check_text(pdf_text, paper, allow_font_codes=True)
        for marker in ("??", "[?]"):
            if marker in pdf_text:
                raise ValueError(f"Unresolved reference {marker!r} in {paper}")
        for marker in ("Automated Tools Used in the Preparation of the Paper", "Lean", "kernel"):
            if marker not in pdf_text:
                raise ValueError(f"Missing manuscript text {marker!r} in {paper}")
        print("The manuscript's tables match the original CSVs. The vector figures and PDF text passed.")
        sources.extend([paper, *(args.paper_dir / "tables").glob("*.tex"),
                        *(args.paper_dir / "figures").glob("*.pdf")])

    if args.repeat_dir:
        check_tables(REPEAT_DATA, args.repeat_dir / "tables")
        check_figures(args.repeat_dir / "figures")
        print("The repeat tables match the archived CSVs. The vector figures passed.")
        sources.extend([*(args.repeat_dir / "tables").glob("*.tex"),
                        *(args.repeat_dir / "figures").glob("*.pdf")])

    for folder, pattern in (("data", "*.csv"), ("figures", "*.pdf"),
                            ("figures", "*.png"), ("tables", "*.tex")):
        sources.extend((args.run_dir / folder).glob(pattern))
    lines = []
    for path in sorted({source.resolve() for source in sources}):
        name = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        lines.append(f"{sha256(path.read_bytes()).hexdigest()}  {name.as_posix()}\n")
    (args.run_dir / "artifact-sources.sha256").write_text(
        "".join(lines), encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    main()
