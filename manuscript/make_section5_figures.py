#!/usr/bin/env python3
"""Generate Section 5 figures/tables from the new manuscript-recurrence runs."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from provenance import verify_source

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dyson-manuscript-mpl")
import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from matplotlib.legend import Legend
from matplotlib.offsetbox import AnchoredOffsetbox, VPacker
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results/manuscript_section5"
MEMORY_DATA = HERE.parent / "results/manuscript_memory_corrected"
TEMPERATURE_DATA = HERE.parent / "results/manuscript_temperature_xi075_epsilon1"
CHAIN50_DATA = HERE.parent / "results/chain50_beta5_T30_Tmax3_20261124"
CHAIN50_REFINED_DATA = HERE.parent / "results/chain50_beta5_T30_Tmax4_D4_p16_20261124"
CHAIN50_NO_BATH_DATA = HERE.parent / "results/chain50_no_bath_T30_20261125"
FIG = HERE / "figures"
plt.rcParams.update(
    {
        "text.usetex": True,
        "pgf.texsystem": "pdflatex",
        "pgf.rcfonts": False,
        "pgf.preamble": r"\usepackage[T1]{fontenc}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 9,
        "axes.labelsize": 10,
        "legend.fontsize": 7.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
    }
)
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
STYLES = ["--", "-.", "-", ":", "--"]


def trajectory(name, data=DATA):
    meta = json.loads((data / (name + ".json")).read_text())
    assert meta["returncode"] == 0
    a = np.genfromtxt(data / (name + ".csv"), delimiter=",", names=True)
    return a


def z(a):
    return a["rho0_0_re"] - a["rho1_1_re"]


def difference(a, b, columns=None):
    """Compare coincident times only; never interpolate mismatched solutions."""
    columns = columns or ["rho0_0_re", "rho1_1_re"]
    pairs = [
        (i, j)
        for i, t in enumerate(a["t"])
        for j, u in enumerate(b["t"])
        if abs(t - u) < 1e-9
    ]
    assert pairs and abs(a["t"][-1] - b["t"][-1]) < 1e-9
    i, j = np.array(pairs).T
    if columns == ["rho0_0_re", "rho1_1_re"]:
        return float(np.max(abs(z(a)[i] - z(b)[j])))
    return float(max(np.max(abs(a[c][i] - b[c][j])) for c in columns))


def axis():
    f, a = plt.subplots(figsize=(3.30, 2.50), layout="constrained")
    a.set(xlabel=r"$t$", ylabel=r"$\langle\sigma_z(t)\rangle$", xlim=(0, 10))
    a.grid(True, color="0.86", linewidth=0.5)
    a.set_axisbelow(True)
    return f, a


def save(f, name):
    f.savefig(FIG / (name + ".pdf"))
    f.savefig(FIG / (name + ".png"), dpi=180)
    plt.close(f)


def rowfile(name, rows):
    (HERE / name).write_text("".join(" & ".join(row) + r"\\" + "\n" for row in rows))


def number(value):
    s = f"{value:.3g}"
    if "e" in s:
        mantissa, exponent = s.split("e")
        s = rf"{mantissa}\times10^{{{int(exponent)}}}"
    return "$" + s + "$"


def reference(a, name):
    q = trajectory(name)
    a.plot(
        q["t"][::2],
        z(q)[::2],
        "o",
        mfc="none",
        mec="black",
        ms=2.6,
        mew=0.6,
        label="i-QuAPI",
        zorder=5,
    )
    return q


def memory_record(name):
    """Use only isolated-process measurements, never the legacy RSS floor."""
    meta = json.loads((MEMORY_DATA / (name + ".json")).read_text())
    original = json.loads((DATA / (name + ".json")).read_text())
    assert meta["config"] == original["config"], name
    assert meta["returncode"] == 0 and not meta["concurrent_accuracy_batch"], name
    assert meta["peak_rss_scope"] == "isolated-child-peak-rss-v1", name
    assert meta["measurement"]["peak_rss_kib"] == int(
        (MEMORY_DATA / (name + ".rss")).read_text()
    ), name
    assert meta["measurement"]["threads"] == meta["config"]["threads"], name
    return meta


def coupling_memory_results():
    """Use isolated reruns with the coupling trajectories' original settings."""
    rows = []
    records = []
    for xi in [0.25, 0.5, 0.75, 1.0]:
        row = [f"${xi:g}$"]
        cases = [("quapi_x0.5_b5", "quapi", 0, 1), (f"xi_x{xi:g}_frods", "frods", 0, 1)]
        cases += [(f"xi_x{xi:g}_r{r}", "hybrid", r, 2) for r in range(4)]
        for name, method, r, threads in cases:
            meta = memory_record(name)
            assert meta["returncode"] == 0
            c = meta["config"]
            m = meta["measurement"]
            expected = dict(
                xi=0.5 if method == "quapi" else xi,
                beta=5,
                dt=0.125,
                steps=80,
                K=12,
                D=4,
                levels=2,
                model="spin",
                method=method,
                r=r,
                threads=threads,
            )
            assert all(c[k] == v for k, v in expected.items()), name
            assert m["threads"] == threads and m["peak_rss_kib"] > 0
            peak = m["peak_rss_kib"] / 1024
            row.append(f"${peak:.1f}$")
            records.append(
                dict(
                    name=name,
                    xi=xi,
                    measurement_xi=c["xi"],
                    method=method,
                    r=r,
                    threads=threads,
                    representative_quapi_measurement=method == "quapi",
                    peak_rss_kib=m["peak_rss_kib"],
                    peak_rss_mib=peak,
                )
            )
        rows.append(row)
    rowfile("section5_memory_xi_rows.tex", rows)
    return records


def cutoff_memory_results():
    methods = [("quapi", 0), ("frods", 0), ("hybrid", 0), ("hybrid", 1), ("hybrid", 2)]
    records = []

    def peak(name):
        meta = memory_record(name)
        records.append(dict(name=name, **meta["measurement"]))
        return f"${meta['measurement']['peak_rss_kib']/1024:.1f}$"

    rows = []
    for K in [8, 10, 12, 15, 20]:
        rows.append(
            [f"${K}$"]
            + [
                (
                    "---"
                    if method == "quapi" and K > 12
                    else peak(f"rss_K{K}_{method}_r{r}")
                )
                for method, r in methods
            ]
        )
    rowfile("section5_memory_K_rows.tex", rows)
    rows = []
    for D in [2, 3, 4, 5]:
        rows.append(
            [f"${D}$"]
            + [
                peak(
                    f"rss_K12_{method}_r{r}"
                    if D == 4 or method == "quapi"
                    else f"rss_D{D}_{method}_r{r}"
                )
                for method, r in methods
            ]
        )
    rowfile("section5_memory_D_rows.tex", rows)
    return records


def memory_tables():
    records = cutoff_memory_results()
    coupling = coupling_memory_results()
    extended = memory_record("extended_K40")["measurement"]
    chain = memory_record("chain11_r1_x1_h0.1_K50_D3_T10")["measurement"]
    chain_timing_source = DATA / "chain11_r1_x1_h0.1_K50_D3_T10.json"
    chain_timing = json.loads(chain_timing_source.read_text())["measurement"]
    values = {
        "ExtendedPeakGiB": f"{extended['peak_rss_kib']/1024**2:.2f}",
        "ChainPeakGiB": f"{chain['peak_rss_kib']/1024**2:.2f}",
        "ChainTotalSeconds": f"{chain_timing['total_seconds']:.2f}",
    }
    (HERE / "section5_resource_values.tex").write_text(
        "% Generated by make_section5_figures.py --memory-only.\n"
        "% RSS: corrected measurements; timings: original test computer.\n"
        + "".join(
            f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in values.items()
        )
    )
    return dict(
        peak_memory_tables=records,
        coupling_peak_memory=coupling,
        extended_resources=dict(peak_rss_kib=extended["peak_rss_kib"]),
        chain_resources=dict(
            peak_rss_kib=chain["peak_rss_kib"],
            timing_source=str(chain_timing_source.relative_to(HERE.parent)),
            **{
                key: chain_timing[key]
                for key in (
                    "threads",
                    "initialization_seconds",
                    "propagation_seconds",
                    "total_seconds",
                )
            },
        ),
    )


def chain_radius_plot(xi, fine_by_radius):
    """Compare the two radii at the same time step, memory, and degree cutoff."""
    f, a = axis()
    a.set(ylabel=r"$P_j(t)$")
    cm = plt.get_cmap("turbo")
    for j in range(11):
        r0, r1 = fine_by_radius[0], fine_by_radius[1]
        a.plot(r0["t"], r0[f"rho{j}_{j}_re"], color=cm(j / 11), lw=1, label=rf"${j+1}$")
        a.plot(
            r1["t"][::8],
            r1[f"rho{j}_{j}_re"][::8],
            ls="none",
            marker="o",
            ms=2.3,
            mfc="none",
            mec=cm(j / 11),
            mew=0.6,
        )
    sites = a.legend(
        ncol=4, title="Site $j$", fontsize=6.5, title_fontsize=7, loc="upper right"
    )
    a.add_artist(sites)
    a.legend(
        handles=[
            Line2D([], [], color="black", lw=1, label=r"$r=0$"),
            Line2D(
                [],
                [],
                color="black",
                ls="none",
                marker="o",
                ms=2.3,
                mfc="none",
                mew=0.6,
                label=r"$r=1$",
            ),
        ],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        frameon=False,
    )
    save(f, f"section5_chain_radius_{xi:g}")


def chain_memory_plot(radius, runs, fine):
    """Plot Figure 8 without the T_max=1.5 case (K=15 at dt=.1)."""
    Ks = sorted(runs)
    f, a = plt.subplots(figsize=(3.30, 2.50), layout="constrained")
    for j, K in enumerate(Ks):
        if K == 15:
            continue
        v = runs[K]
        late = v["t"] >= 3 - 1e-10
        a.plot(
            v["t"][late],
            v["rho0_0_re"][late],
            lw=1.1,
            ls=["--", "-.", "-", ":", "--", "-"][j % 6],
            color=plt.get_cmap("viridis")(j / max(1, len(Ks) - 1) * 0.85),
            label=rf"$T_{{\max}}={K*.1:g}$",
        )
    late = fine["t"] >= 3 - 1e-10
    a.plot(
        fine["t"][late],
        fine["rho0_0_re"][late],
        color="black",
        ls="-.",
        lw=1.2,
        label=r"$\Delta t=0.05,\ D_{\max}=4,\ T_{\max}=1$",
    )
    a.set(xlabel=r"$t$", ylabel=r"$P_1(t)$", xlim=(3, 10), ylim=(0, 0.12))
    a.grid(True, color="0.86", linewidth=0.5)
    a.set_axisbelow(True)
    handles, labels = a.get_legend_handles_labels()
    top = Legend(a, handles[-1:], labels[-1:], frameon=False, borderpad=0)
    below = Legend(a, handles[:-1], labels[:-1], ncol=2, frameon=False, borderpad=0)
    content = VPacker(
        children=[top._legend_box, below._legend_box], align="left", pad=0, sep=3
    )
    legend = AnchoredOffsetbox(
        loc="lower right", child=content, pad=0.4, borderpad=0.5, frameon=True
    )
    legend.patch.set(facecolor="white", edgecolor="0.8", alpha=0.8)
    a.add_artist(legend)
    save(f, f"section5_chain_memory_r{radius}")


def chain_memory_table(runs):
    """Per-level memory differences for Table 7, at r=0 and D_max=3."""
    pairs = [(10, 20), (20, 30), (30, 40), (40, 50)]
    changes = []
    for ka, kb in pairs:
        a, b = runs[ka], runs[kb]
        assert np.array_equal(a["t"], b["t"])
        assert abs(a["t"][0]) < 1e-12 and abs(a["t"][-1] - 10) < 1e-12
        changes.append(
            [
                float(np.max(abs(a[f"rho{j}_{j}_re"] - b[f"rho{j}_{j}_re"])))
                for j in range(11)
            ]
        )
    records = [dict(level=j + 1, changes=[v[j] for v in changes]) for j in range(11)]
    rowfile(
        "section5_chain_memory_rows.tex",
        [[f"${v['level']}$"] + [number(x) for x in v["changes"]] for v in records],
    )
    return dict(
        r=0,
        D=3,
        dt=0.1,
        final_time=10,
        memory_changes=[[a * 0.1, b * 0.1] for a, b in pairs],
        levels=records,
    )


def chain50_population_map(times, population, figure):
    """Use identical axes and color normalization for every Figure 9 panel."""
    f, ax = plt.subplots(figsize=(3.30, 2.50), layout="constrained")
    pc = ax.pcolormesh(
        times,
        np.arange(1, 51),
        population.T,
        shading="nearest",
        cmap="viridis",
        norm=PowerNorm(0.5, vmin=0, vmax=1),
        rasterized=True,
    )
    ax.set(xlabel=r"$t$", ylabel=r"Site $j$", xlim=(0, 30), ylim=(0.5, 50.5))
    ax.grid(True, color="white", alpha=0.35, linewidth=0.4)
    f.colorbar(
        pc, ax=ax, label=r"$P_j(t)$", ticks=[0, 0.01, 0.1, 0.25, 0.5, 1], pad=0.03
    )
    save(f, figure)


def chain50_no_bath_results():
    """Audit the saved exact isolated-chain trajectory and make the top panel."""
    from hashlib import sha256
    from scipy.linalg import expm

    path = CHAIN50_NO_BATH_DATA / "trajectory.npz"
    with np.load(path, allow_pickle=False) as a:
        times, psi, population = a["t"], a["psi"], a["populations"]
    assert times.shape == (151,) and np.max(abs(times - 0.2 * np.arange(151))) < 1e-12
    assert psi.shape == population.shape == (151, 50)
    assert np.isfinite(psi).all() and np.isfinite(population).all()
    assert np.max(abs(population - abs(psi) ** 2)) < 1e-14
    H = np.eye(50, k=1) + np.eye(50, k=-1)
    initial = np.eye(50, dtype=complex)[:, 0]
    check_indices = [0, 1, 50, 100, 125, 150]
    error = max(
        float(np.max(abs(psi[n] - expm(-1j * times[n] * H) @ initial)))
        for n in check_indices
    )
    norm_error = float(np.max(abs(population.sum(axis=1) - 1)))
    assert error < 1e-12 and norm_error < 1e-12
    figure = "section5_chain50_T30_no_bath_map"
    chain50_population_map(times, population, figure)
    metrics = dict(
        method="exact isolated-chain unitary evolution in the sine eigenbasis",
        configuration=dict(
            levels=50, omega=1, xi=0, initial_site=1, output_dt=0.2, final_time=30
        ),
        max_norm_error=norm_error,
        independent_matrix_exponential_max_amplitude_error=error,
        matrix_exponential_check_times=times[check_indices].tolist(),
        final_mean_site=float(population[-1] @ np.arange(1, 51)),
        final_population_j_gt_40=float(population[-1, 40:].sum()),
        profile_peak_sites={
            str(t): int(population[round(t / 0.2)].argmax() + 1)
            for t in [10, 20, 25, 30]
        },
        trajectory_sha256=sha256(path.read_bytes()).hexdigest(),
        figures=[figure],
    )
    (CHAIN50_NO_BATH_DATA / "manuscript_figure_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    return metrics


def chain50_extended_results(refined=False):
    """Audit and plot the completed beta=5, T=30 fifty-level trajectory."""
    from hashlib import sha256

    data = CHAIN50_REFINED_DATA if refined else CHAIN50_DATA
    c = json.loads((data / "configs.json").read_text())[0]
    expected = dict(
        method="hybrid",
        dt=0.2,
        steps=150,
        K=15,
        D=3,
        r=1,
        xi=1,
        beta=5.0,
        levels=50,
        model="chain",
        threads=8,
        panels=32,
    )
    if refined:
        expected.update(K=20, D=4, threads=16)
    assert all(c[k] == v for k, v in expected.items())
    meta = json.loads((data / (c["name"] + ".json")).read_text())
    assert meta["returncode"] == 0 and meta["config"] == c
    for filename, digest in meta["source_sha256"].items():
        verify_source(HERE.parent, filename, digest)
    path = data / (c["name"] + ".csv")
    report = json.loads((data / "analysis.json").read_text())
    assert (
        report["passed"]
        and report["trajectory_sha256"] == sha256(path.read_bytes()).hexdigest()
    )
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    assert (
        a.shape == (151, 5003) and np.max(abs(a[:, 0] - 0.2 * np.arange(151))) < 1e-11
    )
    v = a[:, 1:5001].reshape(-1, 50, 50, 2)
    rho = v[..., 0] + 1j * v[..., 1]
    assert np.isfinite(rho).all()
    tr = float(np.max(abs(np.trace(rho, axis1=1, axis2=2) - 1)))
    he = float(np.max(np.linalg.norm(rho - rho.conj().transpose(0, 2, 1), axis=(1, 2))))
    assert tr < 1e-9 and he < 1e-9
    mineig = float(np.linalg.eigvalsh((rho + rho.conj().transpose(0, 2, 1)) / 2).min())
    assert abs(mineig - report["min_density_eigenvalue"]) < 1e-12
    population = rho.diagonal(axis1=1, axis2=2).real
    figure = "section5_chain50_T30_D4_map" if refined else "section5_chain50_T30_map"
    chain50_population_map(a[:, 0], population, figure)
    metrics = dict(
        configuration=c,
        measurement=meta["measurement"],
        process_seconds=meta["process_seconds"],
        peak_rss_gib=meta["measurement"]["peak_rss_kib"] / 1024**2,
        max_trace_error=tr,
        max_hermiticity_error=he,
        min_density_eigenvalue=mineig,
        final_mean_site=float(population[-1] @ np.arange(1, 51)),
        final_population_j_gt_40=float(population[-1, 40:].sum()),
        profile_peak_sites={
            str(t): int(population[round(t / c["dt"])].argmax() + 1)
            for t in [10, 20, 25, 30]
        },
        trajectory_sha256=report["trajectory_sha256"],
        figures=[figure],
    )
    if not refined:
        metrics["refined"] = chain50_extended_results(refined=True)
        metrics["no_bath"] = chain50_no_bath_results()
    (data / "manuscript_figure_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    return metrics


def chain_results(require_complete=True):
    # Only the T=10 runs enter the current multilevel figures and comparisons.
    groups = ["chain_T10", "chain_memory"]
    if (DATA / "configs/chain_refinement.json").exists():
        groups.append("chain_refinement")
    configs = [
        c
        for g in groups
        for c in json.loads((DATA / "configs" / f"{g}.json").read_text())
    ]
    if not require_complete:
        # Preview the completed comparisons while long refinements are running.
        configs = [c for c in configs if (DATA / (c["name"] + ".json")).exists()]

    def key(c):
        return c["levels"], c["xi"], c["r"], c["dt"], c["K"], c["D"]

    names = {key(c): c["name"] for c in configs}
    cache = {}

    def get(M, xi, r, h, K, D):
        k = M, xi, r, h, K, D
        if k not in cache:
            cache[k] = trajectory(names[k])
        return cache[k]

    def columns(M):
        return [f"rho{j}_{j}_re" for j in range(M)]

    def delta(a, b, M):
        return difference(a, b, columns(M))

    changes = {}
    radius_changes = {}
    rows = []
    for xi in [0.4, 1.0]:
        changes[str(xi)] = {}
        fine_by_radius = {}
        for radius in [0, 1]:
            fine = get(11, xi, radius, 0.05, 20, 4)
            coarse = get(11, xi, radius, 0.1, 10, 4)
            fine_by_radius[radius] = fine
            runs = [
                get(*key(c))
                for c in configs
                if c["levels"] == 11 and c["xi"] == xi and c["r"] == radius
            ]
            trace_error = max(
                float(
                    np.max(
                        abs(
                            sum(
                                v[f"rho{j}_{j}_re"] + 1j * v[f"rho{j}_{j}_im"]
                                for j in range(11)
                            )
                            - 1
                        )
                    )
                )
                for v in runs
            )
            item = dict(
                time_change=delta(fine, coarse, 11),
                degree_change=delta(coarse, get(11, xi, radius, 0.1, 10, 5), 11),
                memory_change=delta(coarse, get(11, xi, radius, 0.1, 15, 4), 11),
                max_trace_error=trace_error,
            )
            changes[str(xi)][str(radius)] = item
            rows.append(
                [f"${xi:g}$", f"${radius}$"]
                + [
                    number(item[k])
                    for k in [
                        "time_change",
                        "memory_change",
                        "degree_change",
                        "max_trace_error",
                    ]
                ]
            )
        radius_changes[str(xi)] = delta(fine_by_radius[0], fine_by_radius[1], 11)
        chain_radius_plot(xi, fine_by_radius)
    rowfile("section5_chain_rows.tex", rows)

    memory = {}
    checks = []
    trace_cases = []
    for radius in [0, 1]:
        Ks = sorted(
            c["K"]
            for c in configs
            if c["levels"] == 11
            and c["xi"] == 1
            and c["r"] == radius
            and c["dt"] == 0.1
            and c["D"] == 3
        )
        ref = get(11, 1, radius, 0.1, Ks[-1], 3)
        errors = [delta(get(11, 1, radius, 0.1, K, 3), ref, 11) for K in Ks]
        successive = [
            delta(get(11, 1, radius, 0.1, a, 3), get(11, 1, radius, 0.1, b, 3), 11)
            for a, b in zip(Ks, Ks[1:])
        ]
        higher_degree = {}
        for ca, cb in zip(Ks, Ks[1:]):
            if all((11, 1, radius, 0.1, K, 4) in names for K in [ca, cb]):
                higher_degree[f"{ca}-{cb}"] = delta(
                    get(11, 1, radius, 0.1, ca, 4), get(11, 1, radius, 0.1, cb, 4), 11
                )
        memory[str(radius)] = dict(
            K=Ks,
            reference_K=Ks[-1],
            differences_from_longest=errors,
            successive_changes=successive,
            higher_degree_changes=higher_degree,
        )
        chain_memory_plot(
            radius,
            {K: get(11, 1, radius, 0.1, K, 3) for K in Ks},
            get(11, 1, radius, 0.05, 20, 4),
        )
        for c in configs:
            if (
                c["levels"] == 11
                and c["xi"] == 1
                and c["r"] == radius
                and c["dt"] == 0.1
                and c["D"] == 4
                and (11, 1, radius, 0.1, c["K"], 3) in names
            ):
                checks.append(
                    dict(
                        r=radius,
                        K=c["K"],
                        degree_change=delta(
                            get(*key(c)), get(11, 1, radius, 0.1, c["K"], 3), 11
                        ),
                    )
                )
    assert memory["0"]["K"] == memory["1"]["K"]
    level_changes = chain_memory_table(
        {K: get(11, 1, 0, 0.1, K, 3) for K in [10, 20, 30, 40, 50]}
    )

    large = chain50_extended_results()
    for c in configs:
        v = get(*key(c))
        M = c["levels"]
        tr = sum(v[f"rho{j}_{j}_re"] + 1j * v[f"rho{j}_{j}_im"] for j in range(M))
        trace_cases.append(
            dict(
                name=c["name"],
                levels=M,
                xi=c["xi"],
                r=c["r"],
                max_trace_error=float(np.max(abs(tr - 1))),
            )
        )
    trace_cases.append(
        dict(
            name=large["configuration"]["name"],
            levels=50,
            xi=1,
            r=1,
            max_trace_error=large["max_trace_error"],
        )
    )
    trace_bounds = {
        str(M): max(v["max_trace_error"] for v in trace_cases if v["levels"] == M)
        for M in [11, 50]
    }
    return dict(
        chain_changes=changes,
        chain_radius_changes=radius_changes,
        chain_memory=memory,
        chain_memory_by_level=level_changes,
        chain_memory_degree_checks=checks,
        chain50_extended=large,
        chain_trace_bounds=trace_bounds,
        chain_trace_cases=trace_cases,
    )


def temperature_results(data=TEMPERATURE_DATA):
    """Generate Section 5.3 only after auditing its new physical parameters."""
    import sys
    from hashlib import sha256

    sys.path.insert(0, str(HERE.parent / "benchmarks"))
    from audit_temperature_study import audit

    report = audit(data)
    rows = []
    for entry in report["beta_errors"]:
        beta = entry["value"]
        prefix = f"beta_b{beta:g}"
        f, a = axis()
        q = trajectory(prefix + "_quapi", data)
        a.plot(
            q["t"][::2],
            z(q)[::2],
            "o",
            mfc="none",
            mec="black",
            ms=2.6,
            mew=0.6,
            label="QuAPI",
            zorder=5,
        )
        v = trajectory(prefix + "_frods", data)
        a.plot(v["t"], z(v), color=".45", ls="--", lw=1, label="FRODS")
        for r in range(4):
            v = trajectory(prefix + f"_r{r}", data)
            a.plot(
                v["t"],
                z(v),
                color=COLORS[r],
                ls=STYLES[r],
                lw=1.15,
                label=rf"PIFFE, $r={r}$",
            )
        a.legend(ncol=2, loc="upper right")
        # Prevent the standalone TeX page footer from appearing outside the
        # figure box when the PDF is embedded in the manuscript.
        with plt.rc_context(
            {"pgf.preamble": plt.rcParams["pgf.preamble"] + r"\pagestyle{empty}"}
        ):
            save(f, f"section5_beta_{beta:g}")
        rows.append([f"${beta:g}$"] + [number(error) for error in entry["errors"]])
    rowfile("section5_beta_rows.tex", rows)
    metrics = {
        key: report[key]
        for key in (
            "xi",
            "epsilon",
            "omega_c",
            "omega_max",
            "beta_errors",
            "beta_time_changes",
            "beta05_degree_changes",
            "fully_local_errors",
        )
    }
    metrics["temperature_data"] = str(data)
    metrics["table_sha256"] = sha256(
        (HERE / "section5_beta_rows.tex").read_bytes()
    ).hexdigest()
    metrics["figure_sha256"] = {
        f"section5_beta_{beta:g}.pdf": sha256(
            (FIG / f"section5_beta_{beta:g}.pdf").read_bytes()
        ).hexdigest()
        for beta in [5, 2, 1, 0.5]
    }
    metrics["plot_script_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    (data / "figure_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main(temperature_data=TEMPERATURE_DATA):
    metrics = memory_tables()
    from make_spin_convergence_figures import (
        main as spin_convergence,
        order_results,
        DATA as spin_data,
    )

    spin_convergence()
    metrics["spin_convergence"] = json.loads(
        (spin_data / "figure_metrics.json").read_text()
    )
    order_metrics = order_results()
    metrics["orders"] = order_metrics["orders"]
    metrics["order_degree_check"] = order_metrics["order_degree_check"]
    rows = []
    error_records = []
    for value in [0.25, 0.5, 0.75, 1.0]:
        prefix = f"xi_x{value:g}"
        qname = f"quapi_x{value:g}_b5"
        f, a = axis()
        q = reference(a, qname)
        errors = []
        v = trajectory(prefix + "_frods")
        a.plot(v["t"], z(v), color=".45", ls="--", lw=1, label="FRODS")
        errors.append(difference(v, q))
        for r in range(4):
            v = trajectory(prefix + f"_r{r}")
            errors.append(difference(v, q))
            a.plot(
                v["t"],
                z(v),
                color=COLORS[r],
                ls=STYLES[r],
                lw=1.15,
                label=rf"PIFFE, $r={r}$",
            )
        a.legend(ncol=2, loc="upper right")
        save(f, f"section5_xi_{value:g}")
        rows.append([f"${value:g}$"] + [number(e) for e in errors])
        error_records.append(dict(value=value, errors=errors))
    rowfile("section5_xi_rows.tex", rows)
    metrics["xi_errors"] = error_records
    metrics.update(temperature_results(temperature_data))
    f, a = axis()
    for j, K in enumerate([12, 16, 24, 32, 40]):
        v = trajectory(f"extended_K{K}")
        a.plot(
            v["t"],
            z(v),
            color=COLORS[j],
            ls=STYLES[j],
            lw=1.1,
            label=rf"$T_{{\max}}={K*.125:g}$",
        )
    reference(a, "quapi_x1_b5")
    a.set(ylim=(-0.005, 0.16), xlim=(3, 10))
    a.legend(ncol=2)
    save(f, "section5_extended_memory")
    metrics["extended_memory_changes"] = {
        f"{a}-{b}": difference(
            trajectory(f"extended_K{a}"), trajectory(f"extended_K{b}")
        )
        for a, b in [(12, 16), (16, 24), (24, 32), (32, 40)]
    }
    metrics["extended_degree_changes"] = {
        str(K): difference(
            trajectory(f"extended_K{K}"), trajectory(f"extended_K{K}_D5")
        )
        for K in [16, 24]
    }
    metrics["extended_time_changes"] = {
        str(K): difference(
            trajectory(f"extended_K{K}"), trajectory(f"extended_fine_K{2*K}")
        )
        for K in [12, 16, 20]
    }
    rows = []
    for a, b in [(12, 16), (16, 24), (24, 32), (32, 40)]:
        rows.append(
            [
                rf"$T_{{\max}}:{a*.125:g}\to{b*.125:g}$",
                r"$r=2$, $\Delta t=0.125$, $D_{\max}=4$",
                number(metrics["extended_memory_changes"][f"{a}-{b}"]),
            ]
        )
    for K in [16, 24]:
        rows.append(
            [
                r"$D_{\max}:4\to5$",
                rf"$r=2$, $\Delta t=0.125$, $T_{{\max}}={K*.125:g}$",
                number(metrics["extended_degree_changes"][str(K)]),
            ]
        )
    for K in [12, 16, 20]:
        rows.append(
            [
                r"$\Delta t:0.125\to0.0625$",
                rf"$r=2$, $D_{{\max}}=4$, $T_{{\max}}={K*.125:g}$",
                number(metrics["extended_time_changes"][str(K)]),
            ]
        )
    rowfile("section5_extended_rows.tex", rows)
    metrics.update(chain_results())
    metrics["xi1_degree_changes"] = [
        difference(trajectory("xi_x1_r3"), trajectory("xi1_D5")),
        difference(trajectory("xi1_D5"), trajectory("xi1_D6")),
    ]
    metrics["quadrature_change"] = difference(
        trajectory("extended_K12"), trajectory("quadrature64")
    )
    (DATA / "figure_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--chain50-only",
        action="store_true",
        help="Audit and regenerate the current fifty-level T=30 figure only",
    )
    mode.add_argument(
        "--chain-only",
        action="store_true",
        help="Regenerate only the multilevel figures, tables, and metrics",
    )
    mode.add_argument(
        "--memory-only",
        action="store_true",
        help="Regenerate Tables 3--5 and resource values from isolated measurements",
    )
    mode.add_argument(
        "--temperature-only",
        action="store_true",
        help="Audit and regenerate only Section 5.3 at xi=0.75 and epsilon=1",
    )
    parser.add_argument("--temperature-data", type=Path, default=TEMPERATURE_DATA)
    args = parser.parse_args()
    if args.memory_only:
        updates = memory_tables()
        (MEMORY_DATA / "table_metrics.json").write_text(
            json.dumps(updates, indent=2) + "\n"
        )
        print(json.dumps(updates, indent=2))
    elif args.temperature_only:
        print(json.dumps(temperature_results(args.temperature_data), indent=2))
    elif args.chain50_only:
        print(json.dumps(chain50_extended_results(), indent=2))
    elif args.chain_only:
        metrics = json.loads((DATA / "figure_metrics.json").read_text())
        metrics.pop("chain50_changes", None)
        updates = chain_results()
        metrics.update(updates)
        (DATA / "figure_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(updates, indent=2))
    else:
        main(args.temperature_data)
