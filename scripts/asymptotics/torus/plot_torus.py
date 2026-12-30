"""Render torus WPT convergence figures from torus_trials.csv.

Run python plot_torus.py [data directory] [--output output directory].
Requires NumPy, Matplotlib, pdfLaTeX with PGF, and pdftocairo.
"""

import argparse
import csv
from pathlib import Path
import subprocess

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter, StrMethodFormatter
import numpy as np


N_BOOT = 4000
GREEN = "#137335"
DARK_GREEN = "#064724"
GRAY = "#626262"
REFERENCE_COLOR = "#b23028"
STYLE = {
    "backend": "pgf", "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
    "font.family": "serif", "font.size": 9, "axes.linewidth": 0.55,
    "axes.titlesize": 10, "axes.labelsize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.major.width": 0.55, "ytick.major.width": 0.55,
    "xtick.minor.width": 0.40, "ytick.minor.width": 0.40,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "axes.unicode_minus": False,
}


def read_trials(path):
    with path.open(newline="") as file:
        records = list(csv.DictReader(file))
    if not records:
        raise ValueError(f"No trials in {path}.")
    groups = {}
    for row in records:
        d, n, rep = (int(row[key]) for key in ("d", "n", "replicate"))
        if int(row["target_n"]) != n:
            raise ValueError("WPT results must use equal sample sizes")
        if d < 1 or n < 1 or row["method"] != "empirical":
            raise ValueError("Expected empirical-coupling trials at positive dimensions and sizes.")
        error, oracle = (float(row[k]) for k in ("l2_error", "population_l2_error"))
        if not all(np.isfinite(x) and x > 0 for x in (error, oracle)):
            raise ValueError("Logarithmic axes require positive finite errors.")
        cell = groups.setdefault(d, {}).setdefault(n, {})
        if rep in cell:
            raise ValueError(f"Duplicate trial for {(d, n, rep)}.")
        cell[rep] = (error, oracle, int(row["steps"]), int(row.get("tau", 5)))
    return groups


def summarize(d, by_size):
    sizes = np.array(sorted(by_size))
    if len(sizes) < 2:
        raise ValueError(f"At least two sample sizes are needed for d={d}.")
    rng = np.random.default_rng([8217, d, 1])
    boot = []
    points = []
    for n in sizes:
        cell = by_size[n]
        values, oracle, steps, tau = np.array([cell[rep] for rep in sorted(cell)]).T
        if any(np.any(values_ != values_[0]) for values_ in (oracle, steps, tau)):
            raise ValueError(f"Inconsistent simulation settings for {(d, n)}.")
        resampled = np.median(rng.choice(values, size=(N_BOOT, len(values))), axis=1)
        boot.append(resampled)
        low, high = np.quantile(resampled, [0.025, 0.975])
        points.append(dict(d=d, method="empirical", n=n, steps=int(steps[0]), tau=int(tau[0]),
                           replicates=len(values), median=np.median(values),
                           ci_lower=low, ci_upper=high, population_l2_error=oracle[0]))
    if len({p["tau"] for p in points}) != 1:
        raise ValueError("Smoothness must be constant across sample sizes.")
    medians = np.array([point["median"] for point in points])
    slope, intercept = np.polyfit(np.log(sizes), np.log(medians), 1)
    slopes = np.polyfit(np.log(sizes), np.log(boot), 1)[0]
    low, high = np.quantile(slopes, [0.025, 0.975])
    s = points[0]["tau"] - 1
    summary = dict(d=d, method="empirical", fitted_slope=slope, ci_lower=low, ci_upper=high,
                   wavelet_theorem_slope=-s / (5 * s + 2 * d))
    return points, summary, intercept


def slope_table(ax, summary):
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    columns = (0.17, 0.50, 0.83)
    headers = ("Fitted slope", r"95\% CI", "Reference slope")
    values = ("$%.3f$" % summary["fitted_slope"],
              "$[%.3f,%.3f]$" % (summary["ci_lower"], summary["ci_upper"]),
              "$%.3f$" % summary["wavelet_theorem_slope"])
    for x, header, value in zip(columns, headers, values):
        ax.text(x, .72, header, ha="center", va="center", fontsize=8)
        ax.text(x, .29, value, ha="center", va="center", fontsize=8.2)
    for y, weight in ((0.95, .60), (.50, .36), (.06, .60)):
        ax.plot([0.015, 0.985], [y, y], color="black", lw=weight)


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def render(data, output):
    groups = read_trials(Path(data) / "torus_trials.csv")
    dims = sorted(groups)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    all_points, all_slopes = [], []
    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=(3.50 * len(dims) + 0.65, 4.4))
        grid = fig.add_gridspec(2, len(dims), left=0.092 if len(dims) > 1 else 0.17,
                                right=0.987, bottom=0.16, top=0.885,
                                height_ratios=(4.3, 0.68), hspace=0.42, wspace=0.22)
        fig.suptitle("Empirical-coupling parallel transport on the flat torus", fontsize=13, y=0.982)
        axes = []
        for col, d in enumerate(dims):
            ax = fig.add_subplot(grid[0, col], sharey=axes[0] if axes else None)
            axes.append(ax)
            ax.set(xscale="log", yscale="log", xlabel=r"Observations per distribution $n$")
            if col == 0:
                ax.set_ylabel(r"$L^2(\nu)$ error under the uniform source law")
            else:
                ax.tick_params(labelleft=False)
            ax.set_axisbelow(True)
            ax.grid(which="major", color="#c5c5c5", lw=0.45)
            ax.grid(which="minor", color="#dedede", ls=(0, (1.3, 2.4)), lw=0.37)
            points, summary, intercept = summarize(d, groups[d])
            all_points.extend(points)
            all_slopes.append(summary)
            sizes, median, low, high, oracle = [np.array([point[key] for point in points]) for key in
                                                ("n", "median", "ci_lower", "ci_upper", "population_l2_error")]
            ax.fill_between(sizes, low, high, color=GREEN, alpha=0.17, linewidth=0)
            ax.errorbar(sizes, median, yerr=(median-low, high-median), color=GREEN,
                        marker="o", ms=3.3, markerfacecolor="white", markeredgewidth=.8,
                        lw=1, elinewidth=.85, capsize=2.5, capthick=.75, zorder=4)
            fit = np.exp(intercept) * sizes ** summary["fitted_slope"]
            ax.plot(sizes, fit, ":", color=DARK_GREEN, lw=1.35, zorder=3)
            ax.plot(sizes, median[0] * (sizes / sizes[0]) ** summary["wavelet_theorem_slope"],
                    color=REFERENCE_COLOR, ls=(0, (4, 2.5)), lw=1.2)
            ax.plot(sizes, oracle, ls="-.", color=GRAY, lw=1.0)
            ax.set_title(r"$d=%d$" % d, pad=5)
            ax.set_xlim(sizes[0] / 1.12, sizes[-1] * 1.12)
            ticks = sizes[np.linspace(0, len(sizes)-1, min(len(sizes), 7)).round().astype(int)]
            ax.set_xticks(ticks, labels=[str(n) for n in ticks])
            ax.xaxis.set_minor_locator(FixedLocator(np.setdiff1d(sizes, ticks)))
            ax.xaxis.set_minor_formatter(NullFormatter())
            slope_table(fig.add_subplot(grid[1, col]), summary)

        y_min, y_max = axes[0].get_ylim()
        tick_values = [base * 10.0**e for e in range(int(np.floor(np.log10(y_min))),
                                                      int(np.ceil(np.log10(y_max))) + 1)
                       for base in (1, 2, 5) if y_min <= base * 10.0**e <= y_max]
        if len(tick_values) > 7:
            tick_values = tick_values[::2]
        axes[0].yaxis.set_major_locator(FixedLocator(tick_values))
        axes[0].yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axes[0].yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        axes[0].yaxis.set_minor_formatter(NullFormatter())
        handles = [
            Line2D([], [], color=GREEN, marker="o", ms=3.3, markerfacecolor="white",
                   lw=1, label="Median empirical error"),
            Line2D([], [], color=DARK_GREEN, lw=1.35, ls=":", label="Fitted slope"),
            Line2D([], [], color=REFERENCE_COLOR, lw=1.2, ls=(0, (4, 2.5)),
                   label="Wavelet-theorem slope reference"),
            Line2D([], [], color=GRAY, lw=1.0, ls="-.", label="Exact population discretization error"),
        ]
        ci = axes[0].errorbar([], [], yerr=np.empty((2, 0)), color="#444444",
                               fmt="o", markerfacecolor="white", ms=3, capsize=2.5, lw=0.8)
        handles.append(ci)
        fig.legend(handles=handles,
                   labels=[handle.get_label() for handle in handles[:-1]] + [r"Pointwise 95\% CI"],
                   loc="lower center", bbox_to_anchor=(0.5, 0.008),
                   ncol=3 if len(dims) > 1 else 2, frameon=False, fontsize=8,
                   handlelength=2.2, columnspacing=1.4, borderpad=0)
        stem = output / "torus_wpt_loglog"
        fig.savefig(stem.with_suffix(".pdf"), backend="pgf")
        plt.close(fig)
    subprocess.run(["pdftocairo", "-png", "-singlefile", "-r", "1200",
                    str(stem.with_suffix(".pdf")), str(stem)], check=True)
    save_csv(output / "torus_median_intervals.csv", all_points)
    save_csv(output / "torus_slopes.csv", all_slopes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).parent / "dimension_sweep")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    render(args.directory, args.output or args.directory)
