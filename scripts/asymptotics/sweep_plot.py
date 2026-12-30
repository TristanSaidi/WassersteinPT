"""Render the dimension sweep in the style of the LLSIR convergence figures.

Usage: python sweep_plot.py [directory containing trials_dimensions.csv]
The fonts, line styles, and slope guides follow Tristan Saidi's LLSIR
scripts/reg_error.py at commit 96695dea88374d11ab31a8e6552612b47a6c0505.
Requires Matplotlib, NumPy, pdfLaTeX with PGF, and pdftocairo.
"""

import argparse
import csv
from pathlib import Path
import subprocess

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter
import numpy as np


GREEN = "#137335"
DARK_GREEN = "#064724"
RED = "#b23028"
GRAY = "#626262"
STYLE = {
    "backend": "pgf",
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}


def bootstrap_intervals(errors, sizes, seed):
    """Percentile intervals for the median at each n and its fitted log slope."""
    rng = np.random.default_rng(seed)
    medians = np.array([
        np.median(rng.choice(sample, size=(4000, len(sample)), replace=True), axis=1)
        for sample in errors
    ])
    median_limits = np.quantile(medians, [0.025, 0.975], axis=1)
    slopes = np.polyfit(np.log(sizes), np.log(medians), 1)[0]
    return median_limits, np.quantile(slopes, [0.025, 0.975])


def draw_medians(ax, sizes, median, lower, upper):
    """Connect the pointwise intervals lightly and mark their actual endpoints."""
    ax.fill_between(sizes, lower, upper, facecolor=GREEN, alpha=0.20, edgecolor="none")
    ax.errorbar(sizes, median, yerr=[median - lower, upper - median],
                color=GREEN, ecolor=DARK_GREEN, fmt="o-", markersize=2.8,
                linewidth=0.9, markerfacecolor="white", markeredgewidth=0.75,
                elinewidth=0.8, capsize=2.4, capthick=0.7, zorder=4)
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#c5c5c5", linestyle="-", linewidth=0.45)
    ax.grid(which="minor", color="#dedede", linestyle=(0, (1.3, 2.4)), linewidth=0.37)


def save_records(path, records):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def summarize(selected, key):
    """Fit the log median and bootstrap within each independent sample size."""
    selected = np.sort(selected, order=["n", "replicate"])
    sizes = np.unique(selected["n"])
    if len(sizes) < 2:
        raise ValueError("Each dimension needs at least two sample sizes.")
    field = f"{key}_l2_error"
    errors = [selected[field][selected["n"] == n] for n in sizes]
    if any(not np.all(np.isfinite(values) & (values > 0)) for values in errors):
        raise ValueError(f"{field} contains a nonpositive or nonfinite error.")
    median = np.array([np.median(vals) for vals in errors])
    slope, intercept = np.polyfit(np.log(sizes), np.log(median), 1)
    d = int(selected["d"][0])
    smoothness = np.unique(selected["s"])
    if len(smoothness) != 1:
        raise ValueError("The smoothness order must be constant within a dimension.")
    s = float(smoothness[0])
    reference = -s / (2 * s + d) if key == "rkhs" else -s / (5 * s + 2 * d)
    (lower, upper), (low, high) = bootstrap_intervals(errors, sizes, [4528, d, int(key == "wpt")])
    return sizes, lower, median, upper, slope, intercept, reference, low, high


def draw_summary(ax, records):
    """Slope summary in the unused sixth panel."""
    ax.set_axis_off()
    axes_coordinates = ax.transAxes
    ax.text(0.5, 0.97, "Log--log slopes", ha="center", va="top", fontsize=10, transform=axes_coordinates)
    ax.plot([0.005, 0.995], [0.79, 0.79], color="black", lw=0.65, transform=axes_coordinates)
    ax.plot([0.005, 0.995], [0.64, 0.64], color="black", lw=0.38, transform=axes_coordinates)
    columns = (0.047, 0.235, 0.565, 0.9)
    for x, header in zip(columns, (r"$d$", "Fitted", r"95\% CI", "Ref.")):
        ax.text(x, 0.708, header, ha="center", va="center", fontsize=8.5, transform=axes_coordinates)
    row_step = min(0.116, 0.57 / len(records))
    for i, row in enumerate(records):
        y = 0.64 - (i + 0.5) * row_step
        for x, value in zip(columns, (row["d"], f"{row['fitted_slope']:.3f}",
                                       f"[{row['bootstrap_025']:.3f},{row['bootstrap_975']:.3f}]",
                                       f"{row['reference_slope']:.3f}")):
            ax.text(x, y, f"${value}$", ha="center", va="center", fontsize=7.4, transform=axes_coordinates)
    bottom = 0.64 - len(records) * row_step
    ax.plot([0.005, 0.995], [bottom, bottom], color="black", lw=0.65, transform=axes_coordinates)


def draw_figure(data, key, output):
    dims = np.unique(data["d"]).astype(int)
    ncols = 3
    nrows = int(np.ceil((len(dims) + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.15, 2.0 * nrows + 0.87),
                             sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.093, right=0.99, bottom=0.225, top=0.888,
                        hspace=0.39, wspace=0.17)
    title = {"rkhs": "RKHS tangent projection",
             "wpt": "Parallel transport with empirical coupling"}[key]
    fig.suptitle(title, y=0.99, fontsize=13)
    lower, upper = np.inf, -np.inf
    records = []
    interval_records = []
    sizes_all = np.unique(data["n"])
    # Label alternate powers of two, keeping the first and last sample size.
    tick_sizes = list(sizes_all[::2])
    if sizes_all[-1] not in tick_sizes:
        if len(sizes_all) >= 5:
            tick_sizes.pop()
        tick_sizes.append(sizes_all[-1])
    for index, d in enumerate(dims):
        ax = axes.flat[index]
        selected = data[data["d"] == d]
        sizes, median_low, median, median_high, slope, intercept, ref, low, high = summarize(selected, key)
        records.append(dict(estimator=key, d=d, s=int(selected["s"][0]), fitted_slope=slope,
                            bootstrap_025=low, bootstrap_975=high, reference_slope=ref))
        interval_records.extend(dict(estimator=key, d=d, n=int(n), median_l2_error=mid,
                                     bootstrap_025=lo, bootstrap_975=hi)
                                for n, mid, lo, hi in zip(sizes, median, median_low, median_high))
        fit = np.exp(intercept) * sizes**slope
        guide = median[0] * (sizes / sizes[0])**ref
        ax.set_xscale("log")
        ax.set_yscale("log")
        draw_medians(ax, sizes, median, median_low, median_high)
        ax.plot(sizes, fit, color=DARK_GREEN, ls=":", lw=1.45, zorder=3)
        ax.plot(sizes, guide, color=RED, ls=(0, (4, 2.5)), lw=1.1, zorder=2)
        lower = min(lower, median_low.min(), guide.min(), fit.min())
        upper = max(upper, median_high.max(), guide.max(), fit.max())
        if key == "wpt":
            oracle = np.array([selected["population_l2_error"][selected["n"] == n][0]
                               for n in sizes])
            ax.plot(sizes, oracle, "-.", color=GRAY, lw=0.95)
            lower = min(lower, oracle.min())
            upper = max(upper, oracle.max())
        ax.set_title(fr"$d={d}$", pad=4)
        ax.set_xticks(tick_sizes, labels=[f"${int(n)}$" for n in tick_sizes])
        ax.xaxis.set_minor_locator(FixedLocator(np.setdiff1d(sizes_all, tick_sizes)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        # The third panel has no data panel below it in the five-dimension layout.
        if index + ncols >= len(dims):
            ax.tick_params(axis="x", labelbottom=True)

    for ax in axes.flat[len(dims):]:
        ax.set_axis_off()
    draw_summary(axes.flat[len(dims)], records)
    data_axes = list(axes.flat[:len(dims)])
    data_axes[0].set_xlim(sizes_all.min() / 1.15, sizes_all.max() * 1.15)
    data_axes[0].set_ylim(lower / 1.16, upper * 1.16)
    # Include intermediate labelled ticks when the entire figure spans few decades.
    ticks = [base * 10.0**power for power in range(-5, 3) for base in [1, 2, 5]
             if lower / 1.16 <= base * 10.0**power <= upper * 1.16]
    if len(ticks) > 5:
        ticks = [t for t in ticks if not np.isclose(np.log10(t) % 1, np.log10(5))]
    data_axes[0].set_yticks(ticks, labels=[f"${t:g}$" for t in ticks])
    data_axes[0].yaxis.set_minor_formatter(NullFormatter())
    y_label = (r"$\Vert\widehat{\Pi}_{\mu_0}v-\Pi_{\mu_0}v\Vert_{L^2(\mu_0)}$"
               if key == "rkhs" else r"$\Vert\widehat v_N-v_1\Vert_{L^2(\mu_1)}$")
    fig.text(0.012, 0.55, y_label, rotation=90, ha="left", va="center", fontsize=10)
    label = r"Observations per distribution $n$" if key == "wpt" else r"Number of source samples $n$"
    fig.text(0.54, 0.135, label, ha="center", va="center", fontsize=10)

    handles = [
        Line2D([], [], color=GREEN, marker="o", ms=3.5, markerfacecolor="white", lw=0.9,
               label="Median error"),
        Line2D([], [], color=DARK_GREEN, ls=":", lw=1.45, label="Fitted slope"),
        Line2D([], [], color=RED, ls=(0, (4, 2.5)), lw=1.1,
               label="RKHS slope reference" if key == "rkhs" else "Wavelet-pipeline reference"),
        Patch(fc=GREEN, alpha=0.20, label=r"95\% bootstrap CI for median"),
    ]
    if key == "wpt":
        handles.append(Line2D([], [], color=GRAY, ls="-.", lw=0.95,
                              label="Population discretization"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.003),
               ncol=3 if key == "wpt" else 4, handlelength=2.4, columnspacing=1.4,
               frameon=False, fontsize=8.3)
    stem = output / f"{key}_dimensions"
    fig.savefig(stem.with_suffix(".pdf"), backend="pgf")
    plt.close(fig)
    subprocess.run(["pdftocairo", "-png", "-singlefile", "-r", "1200",
                    str(stem.with_suffix(".pdf")), str(stem)], check=True)
    return records, interval_records


def make_plots(directory):
    directory = Path(directory)
    data = np.atleast_1d(np.genfromtxt(directory / "trials_dimensions.csv",
                                      delimiter=",", names=True))
    if not np.array_equal(data["target_n"], data["n"]):
        raise ValueError("The WPT sweep requires equal sample sizes.")
    with mpl.rc_context(STYLE):
        rkhs, rkhs_medians = draw_figure(data, "rkhs", directory)
        wpt, wpt_medians = draw_figure(data, "wpt", directory)
    save_records(directory / "slopes_dimensions.csv", rkhs + wpt)
    save_records(directory / "median_intervals_dimensions.csv", rkhs_medians + wpt_medians)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).parent)
    make_plots(parser.parse_args().directory)
