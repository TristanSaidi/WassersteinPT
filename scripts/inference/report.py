"""Summarize entrywise bootstrap coverage and draw the Gaussian WPT panels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.wpt import param_names

HERE = Path(__file__).resolve().parent
TARGETS = {"a": r"Tangent shift $a_0^*$", "A": r"Linear part $A_0^*$",
           "mean": r"Mean $m_1^*$", "cov": r"Covariance $\Sigma_1^*$"}


def write_csv(path, rows):
    """Publish a complete CSV only after all rows have been written."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def block_summary(path, d):
    """Average entrywise scores within each vector or upper triangle."""
    groups = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            n, name = int(row["n"]), row["param"]
            by_name = groups.setdefault(n, {})
            if name in by_name:
                raise ValueError(f"Duplicate parameter {name} at n={n} in {path}")
            by_name[name] = row

    rows = []
    names = param_names(d)
    for n, data in sorted(groups.items()):
        if set(data) != set(names):
            raise ValueError(f"Incomplete or unexpected parameter set at n={n} in {path}")
        for target in TARGETS:
            block = [data[k] for k in names if k.startswith(target + "[")]

            def column(key):
                return np.array([float(row[key]) for row in block])

            coverage = column("coverage")
            if not np.all((0 <= coverage) & (coverage <= 1)):
                raise ValueError(f"Invalid coverage at n={n} in {path}")
            rows.append(dict(d=d, n=n, block=target, params=len(block),
                             abs_bias=np.abs(column("bias")).mean(), rmse=column("rmse").mean(),
                             se_ratio=(column("boot_se") / column("emp_se")).mean(),
                             coverage=coverage.mean(), minimum=coverage.min(), maximum=coverage.max(),
                             ci_length=column("ci_length").mean()))
    if not rows:
        raise ValueError(f"No simulation rows in {path}")
    return rows


def plot_coverage(rows, level, output):
    """Plot mean and min–max coverage across entries within each target."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, NullLocator, PercentFormatter

    dims = sorted({r["d"] for r in rows})
    green, dark, red = "#137335", "#064724", "#b23028"
    style = {"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 10,
             "pdf.fonttype": 42, "axes.linewidth": 0.55, "axes.edgecolor": "#636963",
             "xtick.labelsize": 9, "ytick.labelsize": 9}
    with mpl.rc_context(style):
        width = max(6.3, 2.04 * len(dims) + 1.0)
        fig, axes = plt.subplots(4, len(dims), squeeze=False, sharey=True,
                                 sharex="col", figsize=(width, 7.65))
        fig.subplots_adjust(left=0.86 / width, right=1 - 0.15 / width, bottom=0.128,
                            top=0.95, hspace=0.17, wspace=0.12)
        extrema = [level] + [r[k] for r in rows for k in ("minimum", "maximum")]
        margin = max(0.002, 0.095 * np.ptp(extrema))
        for j, d in enumerate(dims):
            axes[0, j].set_title(f"$d={d}$", fontsize=12, pad=7)
            for i, (target, label) in enumerate(TARGETS.items()):
                ax = axes[i, j]
                cells = [r for r in rows if r["d"] == d and r["block"] == target]
                n = [r["n"] for r in cells]
                lo, mean, hi = ([r[k] for r in cells] for k in ("minimum", "coverage", "maximum"))
                if j == 0:
                    ax.set_ylabel(label, labelpad=6)
                ax.set_xscale("log", base=2)
                ax.set_xticks(n, labels=[str(x) for x in n])
                ax.xaxis.set_minor_locator(NullLocator())
                ax.set_xlim(n[0] / 1.36, n[-1] * 1.36)
                ax.set_ylim(min(extrema) - margin, max(extrema) + margin)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0 if margin >= .005 else 1))
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#d4d8d5", linewidth=.55)
                ax.tick_params(length=2.5, width=.55)
                ax.axhline(level, color=red, linewidth=1.1, linestyle=(0, (4, 3)))
                ax.vlines(n, lo, hi, colors="#77ac90", linewidth=2)
                ax.plot(n, mean, color=dark, lw=1.2, marker="o", ms=4.6,
                        markerfacecolor="white", markeredgewidth=1.2, markeredgecolor=green)
        fig.text(.5, .067, "Observations per sample $n$", fontsize=11, ha="center")
        handles = [
            Line2D([], [], color=dark, marker="o", mfc="white", mec=green, ms=4.6,
                   lw=1.2, label="Mean across entries"),
            Line2D([], [], color="#77ac90", marker="|", markersize=10, markeredgewidth=2,
                   lw=0, label="Range across entries"),
            Line2D([], [], color=red, lw=1.1, ls=(0, (4, 3)), label=f"Nominal {level * 100:g}%"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .004),
                   ncol=3, frameon=False,
                   fontsize=9.5, columnspacing=1.45, handlelength=2.1)
        fig.savefig(output, bbox_inches="tight", pad_inches=.055)
        plt.close(fig)


def make_report(results, dims, out):
    rows = []
    levels = set()
    methods = set()
    if len(set(dims)) != len(dims):
        raise ValueError("Dimensions must be unique")
    for d in dims:
        source = results / f"coverage_d{d}"
        config = source / "config.json"
        if config.exists():
            settings = json.loads(config.read_text())
            levels.add(settings["level"])
            methods.add(settings["method"])
        elif results.resolve() == (HERE / "results").resolve():
            levels.add(0.95)  # nominal level in the supplied run logs
        else:
            raise ValueError(f"Missing study settings at {config}")
        rows.extend(block_summary(source / "summary.csv", d))
    if len(levels) != 1 or len(methods) > 1:
        raise ValueError("Coverage panels require matching nominal levels and methods")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "blocks.csv", rows)
    plot_coverage(rows, levels.pop(), out / "bw_coverage.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--dims", nargs="+", type=int, default=[2, 20, 50])
    parser.add_argument("--out", type=Path, default=HERE / "output")
    args = parser.parse_args()
    make_report(args.results, args.dims, args.out)


if __name__ == "__main__":
    main()
