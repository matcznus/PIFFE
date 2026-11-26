#!/usr/bin/env python3
"""Run a configured PIFFE convergence study with the unchanged production CLI.

Each process saves its command, configuration, source hashes, full density,
phase timings and peak RSS. Concurrent runs are accuracy experiments only.
"""

import argparse
import concurrent.futures
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/manuscript_spin_wc5_beta2p5"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quapi_worker(config, output):
    import resource
    import numpy as np
    from quapi_reference import QuAPI, bath_eta

    start = time.perf_counter()
    eta = bath_eta(
        config["dt"],
        config["K"] + 1,
        xi=config["xi"],
        beta=config["beta"],
        omega_c=config["omega_c"],
        omega_max=config["omega_max"],
    )
    solver = QuAPI(
        config["dt"],
        eta,
        config["K"] + 1,
        epsilon=config["epsilon"],
        delta=1.0,
        dense=True,
    )
    initialization = time.perf_counter() - start
    propagation = 0.0
    columns = ["t"] + [
        f"rho{i}_{j}_{part}"
        for i in range(2)
        for j in range(2)
        for part in ["re", "im"]
    ]
    with open(output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for n in range(config["steps"] + 1):
            if n:
                start = time.perf_counter()
                rho = solver.step()
                propagation += time.perf_counter() - start
            else:
                rho = solver.rho
            assert np.isfinite(rho).all()
            writer.writerow(
                [n * config["dt"]] + [v for z in rho.flat for v in [z.real, z.imag]]
            )
    print(
        json.dumps(
            dict(
                initialization_seconds=initialization,
                propagation_seconds=propagation,
                total_seconds=initialization + propagation,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                dense=True,
                epsilon=config["epsilon"],
                threads=1,
            )
        )
    )


def run(config, output):
    name = config["name"]
    meta = output / (name + ".json")
    trajectory = output / (name + ".csv")
    sources = [
        "src/main.cpp",
        "include/hybrid.hpp",
        "include/dyson_core.hpp",
        "include/detail/ranked_space.hpp",
        "benchmarks/quapi_reference.py",
        "benchmarks/run_spin_convergence_study.py",
    ]
    hashes = {p: sha(ROOT / p) for p in sources}
    if meta.exists():
        old = json.loads(meta.read_text())
        assert (
            old["config"] == config
            and old["source_sha256"] == hashes
            and old["returncode"] == 0
        ), name
        print("Cached " + name, flush=True)
        return
    if config["method"] == "quapi":
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--quapi-worker",
            json.dumps(config),
            str(trajectory),
        ]
    else:
        raw = output / (name + ".cli.csv")
        rss = output / (name + ".rss")
        command = [
            "/usr/bin/time",
            "-f",
            "%M",
            "-o",
            str(rss),
            str(ROOT / "dyson"),
            "--method",
            "hybrid",
            "--order",
            "2",
            "--residual-rule",
            "manuscript",
            "--model",
            "spin",
            "--epsilon",
            str(config["epsilon"]),
            "--delta",
            "1",
            "--initial",
            "site",
            "--xi",
            str(config["xi"]),
            "--beta",
            str(config["beta"]),
            "--omega-c",
            str(config["omega_c"]),
            "--omega-max",
            str(config["omega_max"]),
            "--modes",
            "400",
            "--bath",
            "discrete",
            "--dt",
            str(config["dt"]),
            "--steps",
            str(config["steps"]),
            "--memory-steps",
            str(config["K"] + 1),
            "--max-degree",
            str(config["D"]),
            "--local-radius",
            str(config["r"]),
            "--influence-panels",
            str(config["panels"]),
            "--threads",
            str(config["threads"]),
            "--max-states",
            "50000000",
            "--max-values",
            "150000000",
            "--output",
            str(raw),
            "--quiet",
        ]
    command = ["prlimit", "--as=12884901888", "--"] + command
    env = dict(
        os.environ,
        OMP_DYNAMIC="FALSE",
        OMP_NUM_THREADS=str(config["threads"]),
        OMP_THREAD_LIMIT=str(config["threads"]),
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    record = dict(
        config=config,
        command=command,
        source_sha256=hashes,
        binary_sha256=sha(ROOT / "dyson"),
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        concurrent_accuracy_batch=True,
    )
    print("Start " + name, flush=True)
    start = time.perf_counter()
    process = subprocess.run(
        command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800
    )
    record.update(
        returncode=process.returncode, process_seconds=time.perf_counter() - start
    )
    (output / (name + ".stdout")).write_text(process.stdout)
    (output / (name + ".stderr")).write_text(process.stderr)
    if process.returncode == 0:
        if config["method"] == "quapi":
            measurement = json.loads(process.stdout)
        else:
            with raw.open() as f:
                rows = list(csv.DictReader(f))
            assert all(
                row["method"] == "hybrid"
                and row["residual_rule"] == "manuscript"
                and int(row["local_radius"]) == config["r"]
                and int(row["max_degree"]) == config["D"]
                for row in rows
            )
            fields = [
                f"rho{i}_{j}_{part}"
                for i in range(2)
                for j in range(2)
                for part in ["re", "im"]
            ]
            with trajectory.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["t"] + fields)
                for row in rows:
                    writer.writerow(
                        [row["time"]] + [row[p.replace("rho", "rho_")] for p in fields]
                    )
            initialization = float(rows[-1]["initialization_seconds"])
            # CLI step timings exclude constructor setup recorded at t=0.
            total = sum(float(row["step_seconds"]) for row in rows) + float(
                rows[0]["initialization_seconds"]
            )
            measurement = dict(
                initialization_seconds=initialization,
                propagation_seconds=total - initialization,
                total_seconds=total,
                peak_rss_kib=int(rss.read_text()),
                rule="manuscript",
                exact_self=True,
                epsilon=config["epsilon"],
                threads=config["threads"],
                timing_scope="CLI recorded initialization plus steps; excludes unrecorded constructor work and CSV export",
            )
        record["measurement"] = measurement
        record["trajectory_sha256"] = sha(trajectory)
    meta.write_text(json.dumps(record, indent=2) + "\n")
    process.check_returncode()
    print(
        f"Done {name}: {record['process_seconds']:.2f}s, {measurement['peak_rss_kib']/1024:.1f} MiB",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT / "configs.json")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configs = json.loads(args.config.read_text())
    assert len({c["name"] for c in configs}) == len(configs)
    assert 1 <= args.jobs and args.jobs * max(c["threads"] for c in configs) <= 10
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda c: run(c, args.out.resolve()), configs))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--quapi-worker":
        quapi_worker(json.loads(sys.argv[2]), sys.argv[3])
    else:
        main()
