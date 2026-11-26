"""Recreate all manuscript plots and numerical table fragments from saved data.

Calculations run in a temporary copy so published raw records remain unchanged.
This command does not launch the expensive bath-coupled simulations.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = [
    "section5_order_rows.tex",
    "section5_memory_K_rows.tex",
    "section5_memory_D_rows.tex",
    "section5_memory_xi_rows.tex",
    "section5_beta_rows.tex",
    "section5_chain_memory_rows.tex",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "report.json").exists():
        raise SystemExit("Choose a fresh --out directory to preserve prior outputs.")
    with tempfile.TemporaryDirectory(prefix="piffe-figures-") as temporary:
        work = Path(temporary)
        for folder in ["results", "manuscript", "scripts", "benchmarks", "provenance"]:
            shutil.copytree(
                ROOT / folder,
                work / folder,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )

        def run(command, cwd=work):
            print("Running:", " ".join(map(str, command)), flush=True)
            with (out / "reproduction.log").open("a") as log:
                subprocess.run(
                    command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True
                )

        run([sys.executable, "manuscript/make_coefficient_figure.py"])
        run([sys.executable, "manuscript/make_section5_figures.py"])
        run([sys.executable, "results/chain50_energy_analysis_20261125/analyze.py"])
        shutil.copy2(
            work / "results/chain50_energy_analysis_20261125/energy.csv",
            work / "manuscript/figures/section5_chain50_energy.csv",
        )
        run(
            [
                "pdflatex",
                "-no-shell-escape",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-output-directory=figures",
                "figures/section5_chain50_energy.tex",
            ],
            work / "manuscript",
        )
        table_checks = {}
        for name in TABLES:
            actual = (work / "manuscript" / name).read_text()
            expected = (ROOT / "manuscript" / name).read_text()
            assert actual.split() == expected.split(), f"Table differs: {name}"
            table_checks[name] = "matches archived table fragment"
        actual = np.genfromtxt(
            work / "manuscript/figures/section5_chain50_energy.csv",
            delimiter=",",
            names=True,
        )
        expected = np.genfromtxt(
            ROOT / "manuscript/figures/section5_chain50_energy.csv",
            delimiter=",",
            names=True,
        )
        energy_error = max(
            float(np.max(abs(actual[n] - expected[n]))) for n in actual.dtype.names
        )
        assert energy_error < 1e-12
        figures = sorted(p.name for p in (work / "manuscript/figures").glob("*.pdf"))
        required = sorted(p.name for p in (ROOT / "paper/figures").glob("*.pdf"))
        assert figures == required, (figures, required)
        shutil.copytree(
            work / "manuscript/figures",
            out / "figures",
            ignore=shutil.ignore_patterns("*.aux", "*.log", "*.out"),
        )
        for path in (work / "manuscript").glob("section5_*.tex"):
            shutil.copy2(path, out / path.name)
        for dataset, name in [
            ("manuscript_section5", "figure_metrics.json"),
            ("manuscript_spin_wc5_beta2p5", "figure_metrics.json"),
            ("manuscript_order_wc5_T0p4", "order_metrics.json"),
            ("manuscript_temperature_xi075_epsilon1", "validation.json"),
            ("chain50_energy_analysis_20261125", "summary.json"),
        ]:
            shutil.copy2(
                work / "results" / dataset / name, out / (dataset + "_" + name)
            )
        report = dict(
            passed=True,
            figures=figures,
            tables=table_checks,
            maximum_energy_difference=energy_error,
            scope="Regenerated from supplied raw data; no bath-coupled simulations rerun.",
        )
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
