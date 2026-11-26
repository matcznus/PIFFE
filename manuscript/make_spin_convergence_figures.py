#!/usr/bin/env python3
"""Audit and plot the four independent refinements at epsilon=0 and 1."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from provenance import verify_source
import numpy as np
from make_section5_figures import axis, save, COLORS, STYLES, difference

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/manuscript_spin_wc5_beta2p5"
ORDER_DATA = ROOT / "results/manuscript_order_wc5_T0p4"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name):
    base = ROOT / "results" / name
    meta = json.loads(Path(str(base) + ".json").read_text())
    assert meta["returncode"] == 0
    for source, expected in meta["source_sha256"].items():
        verify_source(ROOT, source, expected)
    path = Path(str(base) + ".csv")
    if "trajectory_sha256" in meta:
        assert digest(path) == meta["trajectory_sha256"]
    a = np.genfromtxt(path, delimiter=",", names=True)
    c = dict(meta["config"])
    if "measurement" in meta:
        m = meta["measurement"]
    else:
        # Screening runs save the original CLI column names and phase timings.
        a.dtype.names = tuple(
            "t" if k == "time" else k.replace("rho_", "rho") for k in a.dtype.names
        )
        c.update(
            method="hybrid",
            steps=round(10 / c["dt"]),
            xi=0.5,
            beta=5,
            threads=2,
            omega_max=4 * c["omega_c"],
        )
        m = dict(meta, rule="manuscript", exact_self=True)
    if c["method"] == "hybrid":
        cmd = meta["command"]
        assert float(cmd[cmd.index("--omega-c") + 1]) == c["omega_c"]
        assert float(cmd[cmd.index("--omega-max") + 1]) == c["omega_max"]
        if "epsilon" in c:
            assert float(cmd[cmd.index("--epsilon") + 1]) == c["epsilon"]
        assert cmd[cmd.index("--residual-rule") + 1] == "manuscript"
    assert len(a) == c["steps"] + 1
    assert np.max(abs(a["t"] - np.arange(len(a)) * c["dt"])) < 1e-11
    rho = np.array(
        [
            [a[f"rho{i}_{j}_re"] + 1j * a[f"rho{i}_{j}_im"] for j in range(2)]
            for i in range(2)
        ]
    ).transpose(2, 0, 1)
    assert np.isfinite(rho).all()
    tr = float(np.max(abs(np.trace(rho, axis1=1, axis2=2) - 1)))
    he = float(np.max(np.linalg.norm(rho - rho.conj().transpose(0, 2, 1), axis=(1, 2))))
    assert tr < 1e-9 and he < 1e-9, (name, tr, he)
    if c["method"] == "quapi":
        assert m["dense"] is True
    else:
        assert m["rule"] == "manuscript" and m["exact_self"] is True
    diagnostic = dict(
        name=name,
        epsilon=c.get("epsilon", 0),
        max_trace_error=tr,
        max_hermiticity_error=he,
        min_density_eigenvalue=float(np.linalg.eigvalsh(rho).min()),
        trajectory_sha256=digest(path),
    )
    return a, c, m, rho, diagnostic


def observable(a):
    return a["rho0_0_re"] - a["rho1_1_re"]


def order_results(data=ORDER_DATA):
    """Audit and generate the short-time order table for the configured bath."""
    configs = sum(
        [
            json.loads((data / name).read_text())
            for name in ["configs_order.json", "configs_order_degree.json"]
        ],
        [],
    )
    cache = {c["name"]: load(data.name + "/" + c["name"]) for c in configs}
    biases = sorted({c["epsilon"] for c in configs})
    assert biases and all(epsilon in [0, 1] for epsilon in biases)
    assert len(cache) == len(configs) == 42 * len(biases)
    by_parameters = {
        (c["epsilon"], c["xi"], c["beta"], c["D"], c["dt"]): cache[c["name"]]
        for c in configs
    }
    assert len(by_parameters) == len(configs)
    omega_c, omega_max = configs[0]["omega_c"], configs[0]["omega_max"]
    final_time = configs[0]["dt"] * configs[0]["steps"]
    time_steps = sorted({c["dt"] for c in configs}, reverse=True)
    assert len(time_steps) == 3 and all(
        abs(a - 2 * b) < 1e-12 for a, b in zip(time_steps, time_steps[1:])
    )
    for c in configs:
        a, actual, _, _, _ = cache[c["name"]]
        assert actual == c
        assert c["method"] == "hybrid" and c["r"] == 1
        assert (c["omega_c"], c["omega_max"]) == (omega_c, omega_max)
        assert c["K"] >= c["steps"] - 1 and abs(a["t"][-1] - final_time) < 1e-12
        assert c["D"] == (5 if c["name"].startswith("order_D5_") else 4)
    rows = []
    orders = []
    checks = []

    def values(xi, beta, degree=4, epsilon=0):
        return [
            float(observable(by_parameters[epsilon, xi, beta, degree, h][0])[-1])
            for h in time_steps
        ]

    def order(v):
        coarse, fine = abs(v[0] - v[1]), abs(v[1] - v[2])
        assert coarse > 0 and fine > 0
        return float(np.log2(coarse / fine))

    for beta in [5, 2, 1]:
        row = [f"${beta}$"]
        for epsilon in biases:
            for xi in [0.25, 0.5, 0.75, 1.0]:
                v = values(xi, beta, epsilon=epsilon)
                orders.append(
                    dict(
                        epsilon=epsilon,
                        xi=xi,
                        beta=beta,
                        values=v,
                        order=order(v),
                        successive_differences=[abs(a - b) for a, b in zip(v, v[1:])],
                    )
                )
                row.append(f"${order(v):.4f}$")
        rows.append(" & ".join(row) + r"\\" + "\n")
    (ROOT / "manuscript/section5_order_rows.tex").write_text("".join(rows))
    for epsilon in biases:
        for xi in [0.25, 1.0]:
            v = values(xi, 5, 5, epsilon)
            original = values(xi, 5, epsilon=epsilon)
            checks.append(
                dict(
                    epsilon=epsilon,
                    xi=xi,
                    beta=5,
                    values=v,
                    order=order(v),
                    final_degree_changes=[abs(a - b) for a, b in zip(v, original)],
                )
            )
    measurements = []
    for name, (_, c, m, _, diagnostic) in cache.items():
        measurements.append(
            dict(
                name=name,
                epsilon=c["epsilon"],
                xi=c["xi"],
                beta=c["beta"],
                omega_c=c["omega_c"],
                omega_max=c["omega_max"],
                final_time=final_time,
                dt=c["dt"],
                K=c["K"],
                D=c["D"],
                r=c["r"],
                threads=c["threads"],
                initialization_seconds=m["initialization_seconds"],
                propagation_seconds=m["propagation_seconds"],
                total_seconds=m["total_seconds"],
                peak_rss_kib=m["peak_rss_kib"],
                timing_scope=m["timing_scope"],
                max_trace_error=diagnostic["max_trace_error"],
                max_hermiticity_error=diagnostic["max_hermiticity_error"],
            )
        )
    with (data / "measurements.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)
    report = dict(
        passed=True,
        experiments=len(cache),
        biases=biases,
        omega_c=omega_c,
        omega_max=omega_max,
        final_time=final_time,
        time_steps=time_steps,
        full_memory=True,
        orders=orders,
        order_degree_check=checks,
        diagnostics=[v[4] for v in cache.values()],
    )
    report["config_sha256"] = {
        name: digest(data / name)
        for name in ["configs_order.json", "configs_order_degree.json"]
    }
    report["analysis_script_sha256"] = digest(Path(__file__))
    report["table_sha256"] = digest(ROOT / "manuscript/section5_order_rows.tex")
    (data / "order_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(data=DATA):
    inputs = json.loads((data / "figure_inputs.json").read_text())
    configs = json.loads((data / "configs.json").read_text())
    beta = configs[0]["beta"]
    omega_c, omega_max = configs[0]["omega_c"], configs[0]["omega_max"]
    assert all(
        (c["beta"], c["omega_c"], c["omega_max"]) == (beta, omega_c, omega_max)
        for c in configs
    )
    names = {data.name + "/" + c["name"] for c in configs}
    for groups in inputs.values():
        for value in groups.values():
            names.update(value if isinstance(value, list) else [value])
    cache = {name: load(name) for name in sorted(names)}
    local_errors = {}
    for epsilon in [0, 1]:
        p = cache[f"{data.name}/verify_local_e{epsilon}_hybrid"][3]
        q = cache[f"{data.name}/verify_local_e{epsilon}_quapi"][3]
        error = float(np.max(abs(p - q)))
        assert error < 1e-8, error
        local_errors[str(epsilon)] = error
    metrics = {}
    time_memories = []
    for epsilon, groups in inputs.items():
        metrics[epsilon] = {}
        q = cache[groups["quapi"]][0] if "quapi" in groups else None
        for parameter in ["K", "dt", "D", "r"]:
            series = [cache[name] for name in groups[parameter]]
            memory = series[0][1]["K"] * series[0][1]["dt"]
            if parameter == "dt":
                time_memories.append(memory)
            f, ax = axis()
            for i, (a, c, _, _, _) in enumerate(series):
                assert c.get("epsilon", 0) == int(epsilon)
                assert (
                    c["xi"] == 0.5
                    and c["beta"] == beta
                    and abs(a["t"][-1] - 10) < 1e-12
                )
                assert c["omega_c"] == omega_c and c["omega_max"] == omega_max
                if parameter == "dt":
                    assert abs(c["K"] * c["dt"] - memory) < 1e-12
                else:
                    assert c["dt"] == 0.1
                for fixed in {
                    "K": ["D", "r"],
                    "dt": ["D", "r"],
                    "D": ["K", "r"],
                    "r": ["K", "D"],
                }[parameter]:
                    assert c[fixed] == series[0][1][fixed]
                symbol = {
                    "K": r"K_{\max}",
                    "dt": r"\Delta t",
                    "D": r"D_{\max}",
                    "r": "r",
                }[parameter]
                ax.plot(
                    a["t"],
                    observable(a),
                    color=COLORS[i],
                    ls=STYLES[i],
                    lw=1.15,
                    label=rf"${symbol}={c[parameter]:g}$",
                )
            if parameter in ["D", "r"] and q is not None:
                qc = cache[groups["quapi"]][1]
                assert qc["dt"] == series[0][1]["dt"] and qc["K"] == series[0][1]["K"]
                assert qc.get("epsilon", 0) == int(epsilon)
                assert qc["beta"] == beta and qc["xi"] == 0.5
                assert qc["omega_c"] == omega_c and qc["omega_max"] == omega_max
                ax.plot(
                    q["t"][::4],
                    observable(q)[::4],
                    "o",
                    mfc="none",
                    mec="black",
                    ms=2.6,
                    mew=0.6,
                    label="QuAPI",
                    zorder=5,
                )
            ax.legend(ncol=2, loc="upper right")
            changes = [difference(x[0], y[0]) for x, y in zip(series, series[1:])]
            finer_values = [v[1][parameter] for v in series[1:]]
            inset = ax.inset_axes([0.56, 0.36, 0.41, 0.30])
            inset.semilogy(
                range(len(changes)),
                changes,
                "o-",
                color="black",
                ms=2.4,
                lw=0.7,
                mfc="white",
                mew=0.6,
            )
            inset.set_xticks(range(len(changes)), [f"{v:g}" for v in finer_values])
            inset.set_xlabel(rf"${symbol}$", fontsize=6, labelpad=0)
            inset.set_title("Successive difference", fontsize=6, pad=3)
            inset.tick_params(axis="both", which="both", labelsize=5.5, pad=1, length=2)
            inset.grid(True, color="0.88", linewidth=0.4)
            inset.set_axisbelow(True)
            save(f, f"section5_spin_e{epsilon}_{parameter}")
            metrics[epsilon][parameter] = dict(
                values=[v[1][parameter] for v in series],
                successive_changes=changes,
                differences_from_last=[difference(v[0], series[-1][0]) for v in series],
            )
            if parameter in ["D", "r"] and q is not None:
                metrics[epsilon][parameter]["quapi_differences"] = [
                    difference(v[0], q) for v in series
                ]
    rows = []
    for name, (_, c, m, _, diagnostic) in cache.items():
        rows.append(
            dict(
                name=name,
                epsilon=c.get("epsilon", 0),
                beta=c["beta"],
                omega_c=c["omega_c"],
                omega_max=c["omega_max"],
                method=c["method"],
                dt=c["dt"],
                K=c["K"],
                D=c["D"],
                r=c["r"],
                threads=c["threads"],
                initialization_seconds=m["initialization_seconds"],
                propagation_seconds=m["propagation_seconds"],
                total_seconds=m["total_seconds"],
                peak_rss_kib=m["peak_rss_kib"],
                timing_scope=m.get(
                    "timing_scope", "original manuscript driver; see saved metadata"
                ),
                max_trace_error=diagnostic["max_trace_error"],
                max_hermiticity_error=diagnostic["max_hermiticity_error"],
            )
        )
    with (data / "measurements.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert all(abs(memory - time_memories[0]) < 1e-12 for memory in time_memories)
    report = dict(
        passed=True,
        experiments=len(cache),
        new_experiments=len(configs),
        omega_c=omega_c,
        omega_max=omega_max,
        beta=beta,
        fully_local_vs_quapi=local_errors,
        time_refinement_memory=time_memories[0],
        final_time=10,
        cases=[v[4] for v in cache.values()],
        notes=f"Raw density matrices, no normalization. Refinements change one numerical parameter; time steps change K to preserve T_max={time_memories[0]:g}. Concurrent accuracy runs are not matched performance trials.",
    )
    report["figure_inputs_sha256"] = digest(data / "figure_inputs.json")
    report["plot_script_sha256"] = digest(Path(__file__))
    (data / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    (data / "figure_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument(
        "--order-only", action="store_true", help="audit and regenerate Table 2 only"
    )
    parser.add_argument("--order-data", type=Path, default=ORDER_DATA)
    args = parser.parse_args()
    if args.order_only:
        print(json.dumps(order_results(args.order_data.resolve()), indent=2))
    else:
        main(args.data.resolve())
