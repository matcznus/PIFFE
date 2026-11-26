#!/usr/bin/env python3
"""Audit the new Section 5.3 runs and compute comparisons on common times."""

import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from provenance import verify_source
import numpy as np
from run_temperature_study import ROOT, DEFAULT, RSS_SCOPE, SOURCES, sha


def observable(array):
    return array["rho0_0_re"] - array["rho1_1_re"]


def difference(first, second):
    assert abs(first["t"][-1] - second["t"][-1]) < 1e-10
    pairs = [
        (i, j)
        for i, t in enumerate(first["t"])
        for j, u in enumerate(second["t"])
        if abs(t - u) < 1e-10
    ]
    assert len(pairs) == min(len(first), len(second))
    i, j = np.array(pairs).T
    return float(np.max(abs(observable(first)[i] - observable(second)[j])))


def audit(data=DEFAULT):
    data = Path(data)
    configs = json.loads((data / "configs/all.json").read_text())
    manifest = json.loads((data / "manifest.json").read_text())
    assert len(configs) == len({c["name"] for c in configs}) == 38
    assert {c["name"] for c in configs} == set(
        manifest["figure_runs"] + manifest["check_runs"]
    )
    records = []
    arrays = {}
    densities = {}
    for config in configs:
        name = config["name"]
        meta = json.loads((data / (name + ".json")).read_text())
        measurement = meta["measurement"]
        assert meta["returncode"] == 0 and meta["config"] == config, name
        assert meta["peak_rss_scope"] == RSS_SCOPE, name
        assert set(meta["source_sha256"]) == set(SOURCES)
        for path, expected in meta["source_sha256"].items():
            assert sha(data / "source" / path) == expected, (name, path)
            verify_source(ROOT, path, expected)
        # Historical executable hashes remain in metadata. This source release
        # verifies the source snapshot and trajectory, not an omitted old binary.
        assert sha(data / (name + ".csv")) == meta["trajectory_sha256"], name
        assert (
            int((data / (name + ".rss")).read_text().strip())
            == measurement["peak_rss_kib"]
            > 0
        )
        for key, expected in dict(
            xi=0.75, epsilon=1.0, delta=1.0, omega_c=2.5, omega_max=10.0, modes=400
        ).items():
            assert config[key] == measurement[key] == expected, (name, key)
        for key in ("beta", "dt", "steps", "K", "threads"):
            assert measurement[key] == config[key], (name, key)
        command = meta["command"]
        assert command[:3] == ["/usr/bin/time", "-f", "%M"]
        if config["method"] == "quapi":
            assert measurement["dense"] is True and measurement["threads"] == 1
            assert json.loads(command[command.index("--quapi-worker") + 1]) == config
        else:
            assert measurement["rule"] == "manuscript"
            assert measurement["exact_self"] == (config["method"] == "hybrid")
            assert measurement["D"] == config["D"] and measurement["r"] == config["r"]
            at = next(
                i
                for i, arg in enumerate(command)
                if Path(arg).name == "spin_temperature_experiment"
            )
            keys = (
                "dt",
                "steps",
                "K",
                "D",
                "r",
                "xi",
                "beta",
                "epsilon",
                "delta",
                "omega_c",
                "omega_max",
                "modes",
                "threads",
                "panels",
            )
            assert command[at + 1 : at + 15] == [str(config[key]) for key in keys]
            assert command[-1] == str(int(config["method"] == "hybrid"))
        assert (
            measurement["initialization_seconds"] >= 0
            and measurement["propagation_seconds"] >= 0
        )
        assert (
            abs(
                measurement["total_seconds"]
                - measurement["initialization_seconds"]
                - measurement["propagation_seconds"]
            )
            < 1e-8
        )
        array = np.genfromtxt(data / (name + ".csv"), delimiter=",", names=True)
        assert len(array) == config["steps"] + 1
        assert np.max(abs(array["t"] - config["dt"] * np.arange(len(array)))) < 1e-10
        assert abs(array["t"][-1] - 10.0) < 1e-10
        rho = np.array(
            [
                [
                    array[f"rho{i}_{j}_re"] + 1j * array[f"rho{i}_{j}_im"]
                    for j in range(2)
                ]
                for i in range(2)
            ]
        ).transpose(2, 0, 1)
        assert np.isfinite(rho).all(), name
        assert np.max(abs(rho[0] - np.diag([1.0, 0.0]))) < 1e-14
        trace_error = float(np.max(abs(np.trace(rho, axis1=1, axis2=2) - 1)))
        hermiticity_error = float(
            np.max(np.linalg.norm(rho - rho.conj().transpose(0, 2, 1), axis=(1, 2)))
        )
        minimum_eigenvalue = float(
            np.linalg.eigvalsh((rho + rho.conj().transpose(0, 2, 1)) / 2).min()
        )
        assert trace_error < 1e-9 and hermiticity_error < 1e-9, (
            name,
            trace_error,
            hermiticity_error,
        )
        arrays[name] = array
        densities[name] = rho
        records.append(
            dict(
                name=name,
                role=config["role"],
                method=config["method"],
                xi=config["xi"],
                epsilon=config["epsilon"],
                beta=config["beta"],
                dt=config["dt"],
                K=config["K"],
                D=config["D"],
                r=config["r"],
                threads=config["threads"],
                initialization_seconds=measurement["initialization_seconds"],
                propagation_seconds=measurement["propagation_seconds"],
                total_seconds=measurement["total_seconds"],
                process_seconds=meta["process_seconds"],
                peak_rss_kib=measurement["peak_rss_kib"],
                max_trace_error=trace_error,
                max_hermiticity_error=hermiticity_error,
                min_density_eigenvalue=minimum_eigenvalue,
                final_sigma_z=float(observable(array)[-1]),
                trajectory_sha256=meta["trajectory_sha256"],
            )
        )
    errors = []
    time_changes = {}
    local_errors = {}
    for beta in [5.0, 2.0, 1.0, 0.5]:
        prefix = f"beta_b{beta:g}"
        reference = arrays[prefix + "_quapi"]
        cases = [prefix + "_frods"] + [prefix + f"_r{r}" for r in range(4)]
        for name in [prefix + "_quapi"] + cases:
            c = next(c for c in configs if c["name"] == name)
            assert (
                c["role"] == "figure"
                and c["dt"] == 0.125
                and c["K"] == 12
                and c["D"] == 4
            )
        errors.append(
            dict(
                value=beta,
                errors=[difference(arrays[name], reference) for name in cases],
            )
        )
        fine = next(c for c in configs if c["name"] == prefix + "_refine")
        assert (
            fine["dt"] == 0.0625
            and fine["K"] == 24
            and fine["D"] == 4
            and fine["r"] == 3
        )
        time_changes[str(beta)] = difference(
            arrays[prefix + "_r3"], arrays[prefix + "_refine"]
        )
        local_errors[str(beta)] = float(
            np.max(
                abs(
                    densities[prefix + "_local_hybrid"]
                    - densities[prefix + "_local_quapi"]
                )
            )
        )
        assert local_errors[str(beta)] < 1e-8
    degree_changes = [
        difference(arrays[first], arrays[second])
        for first, second in [("beta_b0.5_r3", "beta05_D5"), ("beta05_D5", "beta05_D6")]
    ]
    for degree in [5, 6]:
        c = next(c for c in configs if c["name"] == f"beta05_D{degree}")
        assert c["dt"] == 0.125 and c["K"] == 12 and c["D"] == degree and c["r"] == 3
    with (data / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = dict(
        passed=True,
        experiments=len(records),
        figure_runs=24,
        xi=0.75,
        epsilon=1.0,
        omega_c=2.5,
        omega_max=10.0,
        final_time=10.0,
        beta_errors=errors,
        beta_time_changes=time_changes,
        beta05_degree_changes=degree_changes,
        fully_local_errors=local_errors,
        max_trace_error=max(row["max_trace_error"] for row in records),
        max_hermiticity_error=max(row["max_hermiticity_error"] for row in records),
        min_density_eigenvalue=min(row["min_density_eigenvalue"] for row in records),
        diagnostics=records,
        config_sha256=sha(data / "configs/all.json"),
        manifest_sha256=sha(data / "manifest.json"),
        analysis_sha256=sha(Path(__file__)),
        packages={
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "matplotlib")
        },
        notes="Comparisons use common output times, identical physical parameters and T=10. "
        "Time checks keep K*dt=1.5; degree checks keep dt and K fixed. "
        "Differences from QuAPI at the same finite memory and time step are not errors "
        "relative to a converged solution. Eigenvalues are diagnostics, not pass/fail criteria. "
        "No density normalization or positivity repair is applied. "
        "Concurrent accuracy runs are not performance comparisons.",
    )
    (data / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT)
    report = audit(parser.parse_args().data)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "diagnostics"},
            indent=2,
        )
    )
