#!/usr/bin/env python3
"""Run Section 5.3 at a specified bias, preserving trajectories and provenance."""

import argparse
import concurrent.futures
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/manuscript_temperature_xi075_epsilon1"
SOURCES = [
    "benchmarks/spin_temperature_experiment.cpp",
    "benchmarks/run_temperature_study.py",
    "benchmarks/quapi_reference.py",
    "include/hybrid.hpp",
    "include/dyson_core.hpp",
    "include/detail/ranked_space.hpp",
]
RSS_SCOPE = "isolated-child-peak-rss-v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quapi_worker(config, output):
    import resource
    import numpy as np
    from quapi_reference import QuAPI, bath_eta

    memory = config["K"] + 1 if config["K"] else 0
    start = time.perf_counter()
    eta = bath_eta(
        config["dt"],
        memory or config["steps"],
        xi=config["xi"],
        beta=config["beta"],
        omega_c=config["omega_c"],
        omega_max=config["omega_max"],
        modes=config["modes"],
    )
    solver = QuAPI(
        config["dt"],
        eta,
        memory,
        epsilon=config["epsilon"],
        delta=config["delta"],
        dense=True,
    )
    initialization = time.perf_counter() - start
    propagation = 0.0
    with open(output, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["t"]
            + [
                f"rho{i}_{j}_{part}"
                for i in range(2)
                for j in range(2)
                for part in ("re", "im")
            ]
        )
        for n in range(config["steps"] + 1):
            if n:
                start = time.perf_counter()
                rho = solver.step()
                propagation += time.perf_counter() - start
            else:
                rho = solver.rho
            if not np.isfinite(rho).all():
                raise ValueError("Nonfinite QuAPI density")
            writer.writerow(
                [n * config["dt"]]
                + [value for z in rho.flat for value in (z.real, z.imag)]
            )
    measurement = {
        key: config[key]
        for key in (
            "epsilon",
            "delta",
            "xi",
            "beta",
            "omega_c",
            "omega_max",
            "modes",
            "dt",
            "steps",
            "K",
        )
    }
    measurement.update(
        method="QuAPI",
        dense=True,
        threads=1,
        initialization_seconds=initialization,
        propagation_seconds=propagation,
        total_seconds=initialization + propagation,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(json.dumps(measurement))


def run(config, output, binary, concurrent):
    name = config["name"]
    metadata = output / (name + ".json")
    trajectory = output / (name + ".csv")
    hashes = {name: sha(ROOT / name) for name in SOURCES}
    binary_hash = sha(binary)
    if metadata.exists():
        old = json.loads(metadata.read_text())
        assert old["config"] == config and old["source_sha256"] == hashes, name
        assert old["binary_sha256"] == binary_hash and old["returncode"] == 0, name
        assert old["trajectory_sha256"] == sha(trajectory), name
        assert old["peak_rss_scope"] == RSS_SCOPE, name
        print("Cached " + name, flush=True)
        return
    if config["method"] == "quapi":
        assert config["threads"] == 1
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--quapi-worker",
            json.dumps(config),
            str(trajectory),
        ]
    else:
        assert config["method"] in ("hybrid", "frods")
        assert config["method"] != "frods" or config["r"] == 0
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
        command = [str(binary)] + [str(config[key]) for key in keys]
        command += [str(trajectory), str(int(config["method"] == "hybrid"))]
    rss = output / (name + ".rss")
    command = [
        "/usr/bin/time",
        "-f",
        "%M",
        "-o",
        str(rss),
        "--",
        "prlimit",
        f"--as={int(config.get('ram_gib', 12) * 1024**3)}",
        "--",
    ] + command
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(config["threads"]),
        OMP_THREAD_LIMIT=str(config["threads"]),
        OMP_DYNAMIC="FALSE",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    record = dict(
        config=config,
        command=command,
        source_sha256=hashes,
        binary_sha256=binary_hash,
        peak_rss_scope=RSS_SCOPE,
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        platform=platform.platform(),
        concurrent_accuracy_batch=concurrent,
        environment={
            key: env[key]
            for key in (
                "OMP_NUM_THREADS",
                "OMP_THREAD_LIMIT",
                "OMP_DYNAMIC",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    )
    print("Start " + name, flush=True)
    start = time.perf_counter()
    with subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=config.get("timeout", 3600))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
            record["timed_out"] = True
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
        record.update(
            returncode=process.returncode, process_seconds=time.perf_counter() - start
        )
    (output / (name + ".stdout")).write_text(stdout)
    (output / (name + ".stderr")).write_text(stderr)
    if record["returncode"] == 0:
        measurement = json.loads(stdout)
        measurement["driver_peak_rss_kib"] = measurement["peak_rss_kib"]
        measurement["peak_rss_kib"] = int(rss.read_text().strip())
        measurement["timing_scope"] = (
            "solver initialization and propagation; excludes trajectory output and process launch"
        )
        record.update(measurement=measurement, trajectory_sha256=sha(trajectory))
    metadata.write_text(json.dumps(record, indent=2) + "\n")
    if record["returncode"]:
        raise subprocess.CalledProcessError(
            record["returncode"], command, stdout, stderr
        )
    print(
        f"Done {name}: {record['process_seconds']:.2f}s, "
        f"{measurement['peak_rss_kib'] / 1024:.1f} MiB",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    binary = (args.binary or ROOT / "bin/spin_temperature_experiment").resolve()
    configs = json.loads(args.config.read_text())
    assert configs and len({config["name"] for config in configs}) == len(configs)
    assert args.jobs >= 1 and args.jobs * max(c["threads"] for c in configs) <= 10
    for name in SOURCES:
        snapshot = args.out / "source" / name
        if snapshot.exists():
            assert sha(snapshot) == sha(ROOT / name), f"Source changed: {name}"
        else:
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, snapshot)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(
            pool.map(
                lambda config: run(config, args.out.resolve(), binary, args.jobs > 1),
                configs,
            )
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--quapi-worker":
        quapi_worker(json.loads(sys.argv[2]), sys.argv[3])
    else:
        main()
