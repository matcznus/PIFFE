#!/usr/bin/env python3
"""Plot the exact coefficient counts in Section 4.2; no solver runs required."""

import csv
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dyson-manuscript-mpl")
import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt


def coefficient_count(memory, degree):
    """At most one time step has index sum two; all others have sum at most one."""
    linear = sum(2**d * math.comb(memory, d) for d in range(min(degree, memory) + 1))
    quadratic = (
        3
        * memory
        * sum(
            2**d * math.comb(memory - 1, d)
            for d in range(min(degree - 2, memory - 1) + 1)
        )
    )
    return linear + quadratic


def main():
    figures = Path(__file__).resolve().parent / "figures"
    figures.mkdir(exist_ok=True)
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
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "savefig.dpi": 220,
        }
    )
    panels = [
        plt.subplots(figsize=(3.55, 3.25), layout="constrained") for _ in range(2)
    ]
    axes = [ax for _, ax in panels]
    rows = []
    styles = zip(
        (5, 10, 15, 20),
        ("#0072B2", "#E69F00", "#009E73", "#CC79A7"),
        ("o", "s", "^", "D"),
    )
    for memory, color, marker in styles:
        degrees = list(range(memory + 2))
        total = (memory + 1) * 3**memory
        counts = [coefficient_count(memory, degree) for degree in degrees]
        assert counts[0] == 1
        assert all(a <= b <= total for a, b in zip(counts, counts[1:]))
        assert all(value == total for value in counts[memory + 1 :])
        for degree, count in zip(degrees, counts):
            rows.append((memory, degree, count, total, count / total))
        options = dict(
            color=color,
            marker=marker,
            markersize=3,
            linestyle="none",
            label=rf"$K_{{\max}}={memory}$",
        )
        axes[0].plot(degrees, counts, **options)
        axes[1].plot(degrees, [count / total for count in counts], **options)

    axes[0].set(yscale="log", ylim=(0.7, 2e11))
    axes[0].legend(loc="lower right", frameon=True)
    axes[1].set(ylim=(-0.03, 1.05), yticks=[0, 0.2, 0.4, 0.6, 0.8, 1])
    axes[1].legend(loc="lower right", frameon=True)
    for ax in axes:
        ax.set(xlabel=r"$D_{\max}$", xlim=(-0.5, 21.5), xticks=[0, 5, 10, 15, 20])
        ax.grid(True, which="major", color="0.85", linewidth=0.5)
        ax.set_axisbelow(True)
    for (fig, _), name in zip(
        panels, ("coefficient_counts_absolute", "coefficient_counts_relative")
    ):
        for extension in ("pdf", "png"):
            fig.savefig(figures / f"{name}.{extension}")
        plt.close(fig)
    with (figures / "coefficient_counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "K_max",
                "D_max",
                "N_coef_with_cutoff",
                "N_coef_without_cutoff",
                "fraction_kept",
            )
        )
        writer.writerows(rows)
    memory, degree = 20, 4
    count = coefficient_count(memory, degree)
    total = (memory + 1) * 3**memory
    print(f"K_max={memory}, D_max={degree}: {count} / {total} = {count / total:.8g}")


if __name__ == "__main__":
    main()
