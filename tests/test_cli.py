#!/usr/bin/env python3
"""Optional command-line regression checks; uses only Python's standard library."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1] if len(sys.argv) > 1 else "./dyson").resolve()
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    for order in (2, 3):
        results = []
        for workers in (1, 4):
            trajectory = root / f"order{order}_p{workers}.csv"
            correlation = root / f"correlation{order}_p{workers}.csv"
            command = [
                str(binary),
                "--order",
                str(order),
                "--threads",
                str(workers),
                "--dt",
                ".05",
                "--memory-steps",
                "4",
                "--max-open",
                "3",
                "--steps",
                "8",
                "--output",
                str(trajectory),
                "--correlation-output",
                str(correlation),
                "--quiet",
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            with trajectory.open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 9 and all(int(r["order"]) == order for r in rows)
            assert [int(rows[0][f"states_q{q}"]) for q in range(3)] == [1, 0, 0]
            assert all(
                int(r[f"states_q{q}"]) <= int(r[f"allocated_q{q}"])
                for r in rows
                for q in range(3)
            )
            if order == 2:
                assert all(
                    r["allocated_q2"] == "0" and r["states_q2"] == "0" for r in rows
                )
            assert float(rows[-1]["initialization_seconds"]) == float(
                rows[1]["initialization_seconds"]
            )
            with correlation.open() as f:
                coeff = list(csv.DictReader(f))
            assert len(coeff) == (4 if order == 2 else 13)
            assert abs(float(coeff[-1]["time_difference"]) - 0.15) < 1e-14
            results.append(rows)
        for a, b in zip(*results):
            for key in a:
                if key.startswith("rho_"):
                    assert a[key] == b[key], (order, key, a[key], b[key])
    for radius in (0, 1, 2, 7):
        results = []
        for workers in (1, 10):
            trajectory = root / f"hybrid_r{radius}_p{workers}.csv"
            command = [
                str(binary),
                "--method",
                "hybrid",
                "--local-radius",
                str(radius),
                "--threads",
                str(workers),
                "--dt",
                ".05",
                "--memory-steps",
                "4",
                "--max-open",
                "2",
                "--steps",
                "7",
                "--output",
                str(trajectory),
                "--quiet",
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            with trajectory.open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 8
            assert all(r["method"] == "hybrid" and r["order"] == "2" for r in rows)
            assert all(
                r["residual_rule"] == "manuscript" and r["max_degree"] == "2"
                for r in rows
            )
            if radius < 3:
                assert [int(rows[0][f"states_q{q}"]) for q in range(3)] == [0, 1, 0]
                assert all(r["allocated_q0"] == "0" for r in rows)
            assert all(int(r["local_radius"]) == min(radius, 3) for r in rows)
            assert all(float(r["hermiticity_error"]) < 1e-12 for r in rows)
            if radius >= 3:
                assert all(r["allocated_q1"] == "0" for r in rows)
            results.append(rows)
        for a, b in zip(*results):
            for key in a:
                if key.startswith("rho_"):
                    assert a[key] == b[key], (radius, key)
    # Verify the new default and explicit legacy selection against the
    # analytic two-step pure-dephasing polynomials for the CLI's bath.
    h = 0.2
    outputs = {}
    for rule in ("manuscript", "global", "current-degrees"):
        path = root / f"{rule}.csv"
        command = [
            str(binary),
            "--method",
            "hybrid",
            "--residual-rule",
            rule,
            "--local-radius",
            "0",
            "--delta",
            "0",
            "--initial",
            "plus",
            "--dt",
            str(h),
            "--steps",
            "2",
            "--memory-steps",
            "3",
            "--max-degree",
            "2",
            "--output",
            str(path),
            "--quiet",
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        with path.open() as f:
            outputs[rule] = list(csv.DictReader(f))
        assert all(r["residual_rule"] == rule for r in outputs[rule])
    old = float(outputs["global"][-1]["rho_0_1_re"])
    projected = float(outputs["current-degrees"][-1]["rho_0_1_re"])
    new = float(outputs["manuscript"][-1]["rho_0_1_re"])
    first = float(outputs["manuscript"][1]["rho_0_1_re"])
    local = 2 * first * first
    v = 1 - old / local
    assert abs(old - projected) < 1e-14
    assert abs(new - local * (1 - v + v * v / 2)) < 1e-13
    assert abs(new - old) > 1e-8
    # Literal D=0 keeps only local influence.
    path = root / "degree0.csv"
    command = [
        str(binary),
        "--method",
        "hybrid",
        "--local-radius",
        "0",
        "--delta",
        "0",
        "--initial",
        "plus",
        "--dt",
        str(h),
        "--steps",
        "2",
        "--memory-steps",
        "3",
        "--max-degree",
        "0",
        "--output",
        str(path),
        "--quiet",
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert all(r["max_degree"] == "0" and r["allocated_q1"] == "1" for r in rows)
    assert abs(float(rows[-1]["rho_0_1_re"]) - local) < 1e-14
    for args in (
        ["--method", "invalid"],
        ["--method", "hybrid", "--order", "3"],
        ["--residual-rule", "manuscript"],
        ["--max-degree", "0"],
        ["--method", "hybrid", "--residual-rule", "invalid"],
        ["--method", "hybrid", "--max-degree", "-1"],
        ["--method", "hybrid", "--max-degree", "0", "--max-open", "2"],
        ["--local-radius", "1"],
        ["--method", "hybrid", "--local-radius", "-1"],
        ["--method", "hybrid", "--max-values", "1"],
        ["--method", "hybrid", "--influence-panels", "3"],
        ["--order", "1"],
        ["--order", "4"],
        ["--order", "4294967298"],
        ["--threads", "-1"],
        ["--backend", "reference"],
    ):
        result = subprocess.run([str(binary), *args], capture_output=True, text=True)
        assert result.returncode != 0 and "ERROR:" in result.stderr
print(
    "PASS: manuscript default, explicit older rules, quadratic contribution, literal D=0, cutoff metadata; hybrid radius, 1/10-thread agreement, full-local limit; Dyson orders, counts, fixed setup timer, quarter-lag output, invalid options"
)
