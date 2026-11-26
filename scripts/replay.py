"""Rerun one archived simulation, or a complete dataset, into a fresh folder.

Use --list to inspect cases before running. Numerical parameters and requested
worker counts are read from the selected archived metadata. Long simulations
are never started by the figure-regeneration or test commands.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", required=True, help="Directory name under results/"
    )
    parser.add_argument("--name", help="One saved run name, without .json")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Sequentially run all completed cases in dataset",
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "fresh_runs")
    args = parser.parse_args()
    data = ROOT / "results" / args.dataset
    if not data.is_dir() or data.parent != ROOT / "results":
        raise SystemExit("Unknown dataset")
    records = {}
    for path in sorted(data.glob("*.json")):
        item = json.loads(path.read_text())
        if (
            isinstance(item, dict)
            and item.get("returncode") == 0
            and "config" in item
            and (data / (path.stem + ".csv")).exists()
        ):
            records[path.stem] = item
    if args.list:
        for name, item in records.items():
            print(name, json.dumps(item["config"], sort_keys=True))
        return
    if bool(args.name) == bool(args.all):
        raise SystemExit("Choose exactly one of --name or --all (or use --list).")
    names = list(records) if args.all else [args.name]
    out = args.out.resolve() / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        meta = records[name]
        config = meta["config"]
        destination = out / (name + ".csv")
        if destination.exists() or destination.with_suffix(".json").exists():
            raise SystemExit(f"Refusing to overwrite {destination}")
        # Identify the original driver from its recorded command. Rebase only
        # executable/output paths; retain every numerical argument verbatim.
        old = meta["command"]
        markers = {
            "dyson": ROOT / "dyson",
            "manuscript_experiment": ROOT / "bin/manuscript_experiment",
            "spin_temperature_experiment": ROOT / "bin/spin_temperature_experiment",
            "chain50_experiment": ROOT / "bin/chain50_experiment",
        }
        found = [
            (i, markers[Path(arg).name])
            for i, arg in enumerate(old)
            if Path(arg).name in markers
        ]
        if config["method"] == "quapi":
            worker = (
                "run_temperature_study.py"
                if args.dataset == "manuscript_temperature_xi075_epsilon1"
                else "run_spin_convergence_study.py"
            )
            if args.dataset in ("manuscript_section5", "manuscript_memory_corrected"):
                command = [
                    sys.executable,
                    str(ROOT / "benchmarks/manuscript_quapi.py"),
                    json.dumps(config),
                    str(destination),
                ]
            else:
                command = [
                    sys.executable,
                    str(ROOT / "benchmarks" / worker),
                    "--quapi-worker",
                    json.dumps(config),
                    str(destination),
                ]
        else:
            if len(found) != 1:
                raise ValueError(f"Cannot identify original driver for {name}")
            at, binary = found[0]
            command = [str(binary)] + old[at + 1 :]
            # CLI outputs contain extra counters and are converted to the
            # same full-density schema as the archived publication data.
            if binary.name == "dyson":
                raw = out / (name + ".cli.csv")
                command[command.index("--output") + 1] = str(raw)
            else:
                command = [
                    str(destination) if arg.endswith(".csv") else arg for arg in command
                ]
        env = dict(
            os.environ,
            OMP_DYNAMIC="FALSE",
            OMP_NUM_THREADS=str(config["threads"]),
            OMP_THREAD_LIMIT=str(config["threads"]),
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        rss = out / (name + ".rss")
        command = ["/usr/bin/time", "-f", "%M", "-o", str(rss), "--"] + command
        if "ram_gib" in config:
            command = [
                "prlimit",
                f'--as={int(config["ram_gib"]*1024**3)}',
                "--",
            ] + command
        print("Running", name, flush=True)
        start = time.perf_counter()
        # Write stdout/stderr incrementally so long-run progress can be inspected.
        with (out / (name + ".stdout")).open("w") as stdout, (
            out / (name + ".stderr")
        ).open("w") as stderr:
            result = subprocess.run(
                command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr
            )
        record = dict(
            config=config,
            command=command,
            returncode=result.returncode,
            process_seconds=time.perf_counter() - start,
            source_sha256={
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for folder in ["include", "src", "benchmarks"]
                for p in (ROOT / folder).rglob("*")
                if p.suffix in (".hpp", ".cpp", ".py")
            },
            archived_metadata=str((data / (name + ".json")).relative_to(ROOT)),
        )
        if rss.exists() and result.returncode == 0:
            record["peak_rss_kib"] = int(rss.read_text())
        if (
            config["method"] != "quapi"
            and found[0][1].name == "dyson"
            and result.returncode == 0
        ):
            import csv

            with raw.open() as stream:
                rows = list(csv.DictReader(stream))
            fields = [
                f"rho{i}_{j}_{part}"
                for i in range(2)
                for j in range(2)
                for part in ("re", "im")
            ]
            with destination.open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(["t"] + fields)
                writer.writerows(
                    [
                        [row["time"]] + [row[k.replace("rho", "rho_")] for k in fields]
                        for row in rows
                    ]
                )
        if destination.exists():
            record["trajectory_sha256"] = hashlib.sha256(
                destination.read_bytes()
            ).hexdigest()
        destination.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        result.check_returncode()


if __name__ == "__main__":
    main()
