#!/usr/bin/env python3
"""Run/resume explicit JSON configurations, saving raw trajectories and provenance.

Set --jobs and each run's threads so the total worker count fits the host.
Concurrent batches are accuracy experiments, not timing comparisons.
"""

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RSS_SCOPE = "isolated-child-peak-rss-v1"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(c, out, binary, concurrent):
    name = c["name"]
    meta = out / (name + ".json")
    csv = out / (name + ".csv")
    sources = [
        "include/hybrid.hpp",
        "include/dyson_core.hpp",
        "include/detail/ranked_space.hpp",
        "benchmarks/manuscript_experiment.cpp",
        "benchmarks/manuscript_quapi.py",
        "benchmarks/quapi_reference.py",
    ]
    hashes = {p: sha(ROOT / p) for p in sources}
    if meta.exists():
        old = json.loads(meta.read_text())
        if old["config"] != c or old["source_sha256"] != hashes:
            raise ValueError("Stale results: " + name)
        if old.get("peak_rss_scope") != RSS_SCOPE:
            raise ValueError(
                "Legacy RSS measurement: "
                + name
                + "; preserve it and use a new output directory"
            )
        if old.get("returncode") == 0:
            print("Cached " + name, flush=True)
            return
        raise ValueError("Previous failed run: " + name + "; use a new name")
    if c["method"] in ("hybrid", "frods"):
        args = [
            str(binary),
            str(c["dt"]),
            str(c["steps"]),
            str(c["K"] + 1 if c["K"] else 0),
            str(c["D"]),
            str(c["r"]),
            str(c["xi"]),
            str(c["beta"]),
            str(c["levels"]),
            str(c["threads"]),
            str(c["panels"]),
            str(csv),
            c["model"],
            str(int(c["method"] != "frods")),
        ]
    else:
        args = [
            sys.executable,
            str(ROOT / "benchmarks/manuscript_quapi.py"),
            json.dumps(c),
            str(csv),
        ]
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS=str(c["threads"]),
        OMP_THREAD_LIMIT=str(c["threads"]),
        OMP_DYNAMIC="FALSE",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    # Bound a fresh process's address space. A failed run is retained, never silently replaced.
    limit = int(c.get("ram_gib", 12) * 1024**3)
    args = ["prlimit", f"--as={limit}", "--"] + args
    # GNU time forks after replacing the Python process image. Its child thus
    # starts with a small RSS baseline instead of inheriting Python's resident
    # high-water mark through exec. Read the completed child's external peak;
    # keep the driver's own reading separately for comparison.
    rss_file = out / (name + ".rss")
    args = ["/usr/bin/time", "-f", "%M", "-o", str(rss_file), "--"] + args
    record = dict(
        config=c,
        command=args,
        source_sha256=hashes,
        binary_sha256=sha(binary),
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        concurrent_accuracy_batch=concurrent,
        platform=platform.platform(),
        peak_rss_scope=RSS_SCOPE,
        runner_sha256=sha(Path(__file__)),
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
        args,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=ROOT,
        start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=c.get("timeout", 3600))
        except subprocess.TimeoutExpired:
            # Killing only GNU time would leave the simulation running.
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
            record["timed_out"] = True
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
        p = subprocess.CompletedProcess(args, process.returncode, stdout, stderr)
    record.update(returncode=p.returncode, process_seconds=time.perf_counter() - start)
    (out / (name + ".stdout")).write_text(p.stdout)
    (out / (name + ".stderr")).write_text(p.stderr)
    if p.returncode == 0:
        record["measurement"] = json.loads(p.stdout)
        measurement = record["measurement"]
        measurement["driver_peak_rss_kib"] = measurement["peak_rss_kib"]
        measurement["peak_rss_kib"] = int(rss_file.read_text().strip())
    meta.write_text(json.dumps(record, indent=2) + "\n")
    p.check_returncode()
    print(
        f"Done {name}: {record['process_seconds']:.2f}s, {record['measurement']['peak_rss_kib']/1024:.1f} MiB",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "results/manuscript_section5")
    p.add_argument(
        "--binary",
        type=Path,
        default=ROOT / "bin/manuscript_experiment",
    )
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    configs = json.loads(a.config.read_text())
    assert len({c["name"] for c in configs}) == len(configs)
    if a.jobs < 1 or a.jobs * max(c["threads"] for c in configs) > 10:
        raise ValueError("Exceeds ten-worker budget")
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        list(
            pool.map(
                lambda c: run(c, a.out.resolve(), a.binary.resolve(), a.jobs > 1),
                configs,
            )
        )


if __name__ == "__main__":
    main()
