"""Compare small rebuilt-driver runs with archived full-density trajectories."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    report = {}
    with tempfile.TemporaryDirectory(prefix="piffe-smoke-") as folder:
        out = Path(folder)
        # One archived case per experiment family exercises command rebasing.
        choices = [
            ("manuscript_section5", "xi_x0.25_r0"),
            ("manuscript_temperature_xi075_epsilon1", "beta_b5_r0"),
        ]
        order = ROOT / "results/manuscript_order_wc5_T0p4/configs_order.json"
        choices.append(
            ("manuscript_order_wc5_T0p4", json.loads(order.read_text())[0]["name"])
        )
        for dataset, name in choices:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/replay.py"),
                    "--dataset",
                    dataset,
                    "--name",
                    name,
                    "--out",
                    str(out),
                ],
                check=True,
            )
            a = np.genfromtxt(
                out / dataset / (name + ".csv"), delimiter=",", names=True
            )
            b = np.genfromtxt(
                ROOT / "results" / dataset / (name + ".csv"), delimiter=",", names=True
            )
            fields = [n for n in b.dtype.names if n == "t" or n.startswith("rho")]
            assert a.shape == b.shape
            error = max(float(np.max(abs(a[k] - b[k]))) for k in fields)
            assert error < 1e-12, (dataset, name, error)
            report[dataset + "/" + name] = dict(
                maximum_density_or_time_difference=error, rows=len(a)
            )
        # Exercise the long-chain driver cheaply. Three steps cannot reach lag
        # three, so K=3 reproduces the first three archived steps at K=20.
        csv = out / "chain.csv"
        env = dict(
            os.environ, OMP_NUM_THREADS="2", OMP_THREAD_LIMIT="2", OMP_DYNAMIC="FALSE"
        )
        process = subprocess.run(
            [
                str(ROOT / "bin/chain50_experiment"),
                ".2",
                "3",
                "3",
                "4",
                "1",
                "2",
                str(csv),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        a = np.loadtxt(csv, delimiter=",", skiprows=1)
        b = np.loadtxt(
            ROOT
            / "results/chain50_beta5_T30_Tmax4_D4_p16_20261124/chain50_r1_x1_b5_h0.2_K20_D4_T30_p16.csv",
            delimiter=",",
            skiprows=1,
            max_rows=4,
        )
        error = float(np.max(abs(a[:, :5001] - b[:, :5001])))
        assert error < 1e-12, error
        report["chain50_prefix"] = dict(
            maximum_density_or_time_difference=error,
            rows=4,
            scope="Three steps, K=3, D=4, two workers; archived K=20, sixteen workers. No memory cutoff reached.",
        )
    print(json.dumps(dict(passed=True, comparisons=report), indent=2))


if __name__ == "__main__":
    main()
