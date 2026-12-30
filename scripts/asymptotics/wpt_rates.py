"""Closed-form benchmarks for RKHS tangent projection and empirical WPT."""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import k0, k1
from scipy.stats import qmc
from threadpoolctl import threadpool_limits


DIMENSION = 2
TAU = 5
S = TAU - 1
RIDGE_POWER = 2 * S / (2 * S + DIMENSION)
WPT_POWER = S / (5 * S + 2 * DIMENSION)
LENGTH_SCALE = 0.5
RIDGE_FACTOR = 0.1
STEPS_FACTOR = 1.5
START_AXES = np.array([1.0, 0.6])
END_AXES = np.array([0.5, 1.0])
SEED = 20261208
SIZES = (64, 128, 256, 512, 1024, 2048, 4096)


def unit_disk(uniform):
    radius = np.sqrt(uniform[:, 0])
    angle = 2 * np.pi * uniform[:, 1]
    return radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))


def eval_disk(power):
    # Fixed integration rule, independent of all the fitting data.
    return unit_disk(qmc.Sobol(2, scramble=True, seed=918).random_base2(power))


def tangent_truth(points):
    # Gradient of sin(3 x1) cos(4 x2)/5 + 0.35 x1 x2.
    x, y = points.T
    return np.column_stack((
        0.6 * np.cos(3 * x) * np.cos(4 * y) + 0.35 * y,
        -0.8 * np.sin(3 * x) * np.sin(4 * y) + 0.35 * x,
    ))


def tangent_input(points):
    x, y = (points / START_AXES).T
    return tangent_truth(points) + 0.8 * np.column_stack((-y, x)) * START_AXES


def cross_gradient(points):
    """Apply the off-diagonal unit symmetric matrix."""
    return points[:, ::-1]


def wpt_truth(points, time=1.0):
    axes = (1 - time) * START_AXES + time * END_AXES
    return np.linalg.norm(START_AXES) / np.linalg.norm(axes) * cross_gradient(points)


def matern_gradient_block(left, right):
    """Mixed derivatives of the unit-variance Matérn kernel with p = 4."""
    delta_x = left[:, 0, None] - right[None, :, 0]
    delta_y = left[:, 1, None] - right[None, :, 1]
    scale = np.sqrt(8) / LENGTH_SCALE
    radius = scale * np.hypot(delta_x, delta_y)
    # Use the recurrence for K2 and K3 and their exact scaled limits at zero.
    positive_radius = np.where(radius == 0, 1.0, radius)
    z_k1 = positive_radius * k1(positive_radius)
    z2_k2 = positive_radius**2 * k0(positive_radius) + 2 * z_k1
    z3_k3 = positive_radius**2 * z_k1 + 4 * z2_k2
    isotropic = scale**2 / 48 * np.where(radius == 0, 8.0, z3_k3)
    outer = scale**4 / 48 * np.where(radius == 0, 2.0, z2_k2)
    block = np.empty((2 * len(left), 2 * len(right)))
    block[::2, ::2] = isotropic - outer * delta_x**2
    block[1::2, 1::2] = isotropic - outer * delta_y**2
    block[::2, 1::2] = block[1::2, ::2] = -outer * delta_x * delta_y
    return block


def fit_gradient(points, vectors, regularization, counts):
    """Solve the derivative-representer system for normalized weighted loss."""
    size = 2 * len(points)
    gram = np.empty((size, size), order="F")
    # Only the lower triangle is needed by the Cholesky factorization.
    for start in range(0, len(points), 256):
        stop = min(start + 256, len(points))
        gram[2 * start : 2 * stop, : 2 * stop] = matern_gradient_block(
            points[start:stop], points[:stop]
        )
    gram.flat[:: size + 1] += regularization * np.repeat(counts.sum() / counts, 2)
    factor = cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)
    return cho_solve(factor, vectors.ravel(), check_finite=False)


def predict_gradient(points, centers, coefficients):
    vectors = np.empty_like(points)
    for start in range(0, len(points), 256):
        stop = min(start + 256, len(points))
        block = matern_gradient_block(points[start:stop], centers)
        vectors[start:stop] = (block @ coefficients).reshape(-1, DIMENSION)
    return vectors


def empirical_coupling(source, target):
    """Exact quadratic coupling for n source atoms and n/2 target atoms."""
    # The variance rescaling adds only row/column potentials to the costs.
    # It improves conditioning of assignment without changing the minimizer.
    scale = np.sqrt(source.std(axis=0) / target.std(axis=0))
    cost = cdist(source / scale, np.repeat(target, 2, axis=0) * scale, "sqeuclidean")
    rows, slots = linear_sum_assignment(cost)
    paired_rows = np.empty(len(source), dtype=int)
    paired_rows[slots] = rows
    return paired_rows.reshape(-1, 2)


def empirical_wpt(source, target, steps, rng):
    pairs = empirical_coupling(source, target)
    target_block_size = len(target) // steps
    blocks = rng.permutation(len(target))[: steps * target_block_size].reshape(steps, -1)
    step_size = 2 * target_block_size
    regularization = RIDGE_FACTOR * step_size ** (-RIDGE_POWER)
    for index, group in enumerate(blocks):
        previous_time = index / steps
        time = (index + 1) / steps
        starts = source[pairs[group].ravel()]
        ends = np.repeat(target[group], 2, axis=0)
        previous = (1 - previous_time) * starts + previous_time * ends
        values = (
            cross_gradient(previous)
            if index == 0
            else predict_gradient(previous, centers, coefficients)
        )
        if index == steps - 1:
            centers = target[group]
            # Aggregate the incoming vectors by conditional mass. Each of the
            # two arrivals has mass 1/n and the destination has mass 2/n.
            responses = values.reshape(-1, 2, DIMENSION).mean(axis=1)
            counts = np.full(len(centers), 2.0)
        else:
            centers = (1 - time) * starts + time * ends
            responses = values
            counts = np.ones(len(centers))
        coefficients = fit_gradient(centers, responses, regularization, counts)
    return centers, coefficients, step_size, regularization


def population_iterate_scale(steps):
    """Exact scale after N successive population projections on the ellipses."""
    coefficient = 1.0
    for step in range(steps):
        previous = START_AXES + (step / steps) * (END_AXES - START_AXES)
        current = START_AXES + ((step + 1) / steps) * (END_AXES - START_AXES)
        coefficient *= np.dot(current, previous) / np.dot(current, current)
    return coefficient


def l2_error(predicted, truth):
    return np.sqrt(np.mean(np.sum((predicted - truth) ** 2, axis=1)))


def run_trial(job):
    n, replicate, test_power = job
    rng = np.random.default_rng(np.random.SeedSequence([SEED, n, replicate]))
    disk = eval_disk(test_power)
    source = unit_disk(rng.random((n, 2))) * START_AXES
    target = unit_disk(rng.random((n // 2, 2))) * END_AXES
    projection_ridge = RIDGE_FACTOR * n ** (-RIDGE_POWER)
    with threadpool_limits(limits=1):
        coefficients = fit_gradient(source, tangent_input(source), projection_ridge, np.ones(n))
        projection_test = disk * START_AXES
        projection_error = l2_error(
            predict_gradient(projection_test, source, coefficients), tangent_truth(projection_test)
        )
        steps = max(2, round(STEPS_FACTOR * n**WPT_POWER))
        centers, coefficients, step_size, wpt_ridge = empirical_wpt(source, target, steps, rng)
        wpt_test = disk * END_AXES
        wpt_error = l2_error(
            predict_gradient(wpt_test, centers, coefficients), wpt_truth(wpt_test)
        )
    return {
        "n": n, "replicate": replicate, "target_n": n // 2,
        "steps": steps, "projection_rows_per_step": step_size,
        "rkhs_lambda": projection_ridge, "wpt_lambda": wpt_ridge,
        "rkhs_l2_error": projection_error, "wpt_l2_error": wpt_error,
    }


def log_slope(sizes, errors):
    return np.polyfit(np.log(sizes), np.log(errors), deg=1)[0]


def make_plots(rows, output, show_wpt_reference):
    # Import plotting only after the simulation workers finish.
    import subprocess

    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from sweep_plot import DARK_GREEN, GRAY, GREEN, RED, STYLE, bootstrap_intervals, draw_medians, save_records

    plt.rcParams.update(STYLE)
    sizes = np.array(sorted({row["n"] for row in rows}))
    summaries = {}
    interval_records = []
    rows = sorted(rows, key=lambda row: (row["n"], row["replicate"]))
    for key, title, reference in (
        ("rkhs", "RKHS tangent projection", -RIDGE_POWER / 2),
        ("wpt", "Parallel transport with empirical coupling", -WPT_POWER),
    ):
        matrix = np.array([
            [row[f"{key}_l2_error"] for row in rows if row["n"] == n] for n in sizes
        ])
        median = np.median(matrix, axis=1)
        (lower, upper), interval = bootstrap_intervals(matrix, sizes, [1729, int(key == "wpt")])
        slope = log_slope(sizes, median)
        summaries[key] = (slope, interval)
        interval_records.extend(dict(estimator=key, d=2, n=int(n), median_l2_error=mid,
                                     bootstrap_025=lo, bootstrap_975=hi)
                                for n, mid, lo, hi in zip(sizes, median, lower, upper))

        fig, ax = plt.subplots(figsize=(5.55, 3.98))
        fig.subplots_adjust(left=0.145, right=0.98, top=0.885, bottom=0.345)
        ax.set_title(title, fontsize=12, pad=7)
        y_label = (r"$\Vert\widehat{\Pi}_{\mu_0}v-\Pi_{\mu_0}v\Vert_{L^2(\mu_0)}$"
                   if key == "rkhs" else r"$\Vert\widehat v_N-v_1\Vert_{L^2(\mu_1)}$")
        ax.set(xscale="log", yscale="log", xlabel=r"Number of source samples $n$",
               ylabel=y_label)
        draw_medians(ax, sizes, median, lower, upper)
        intercept = np.mean(np.log(median) - slope * np.log(sizes))
        ax.plot(sizes, np.exp(intercept) * sizes**slope, ":", color=DARK_GREEN, lw=1.45,
                label="Log--log fit")
        if key == "rkhs" or show_wpt_reference:
            ref_label = "RKHS slope reference" if key == "rkhs" else "Wavelet-pipeline reference"
            ax.plot(sizes, median[0] * (sizes / sizes[0]) ** reference, color=RED,
                    ls=(0, (4, 2.5)), lw=1.1, label="%s, $%.3f$" % (ref_label, reference))
        if key == "wpt":
            steps = np.array([
                int(next(row["steps"] for row in rows if row["n"] == n)) for n in sizes
            ])
            true_scale = np.linalg.norm(START_AXES) / np.linalg.norm(END_AXES)
            oracle = np.array([abs(population_iterate_scale(count) - true_scale) for count in steps])
            oracle *= np.linalg.norm(END_AXES) / 2
            ax.plot(sizes, oracle, "-.", color=GRAY, lw=0.95, label="Population discretization")
            if not show_wpt_reference:
                ax.plot(sizes, oracle[0] * steps[0] / steps, color=RED, ls=(0, (4, 2.5)),
                        lw=1.1, label=r"$1/N$ reference")
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        ax.xaxis.set_minor_locator(FixedLocator(np.sqrt(sizes[:-1] * sizes[1:])))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(sizes[0] / 1.15, sizes[-1] * 1.15)
        y_min, y_max = ax.get_ylim()
        y_ticks = [value for value in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1)
                   if y_min < value < y_max]
        ax.yaxis.set_major_locator(FixedLocator(y_ticks))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        handles, labels = ax.get_legend_handles_labels()
        handles = [Line2D([], [], color=GREEN, marker="o", ms=3, markerfacecolor="white", lw=0.9),
                   Patch(fc=GREEN, alpha=0.2)] + handles
        labels = ["Median error", r"95\% bootstrap CI for median"] + labels
        fig.text(0.54, 0.183, r"Fitted slope $%.3f$ (95\%% bootstrap CI $[%.3f,%.3f]$)"
                 % (slope, *interval), ha="center", va="center", fontsize=8.8)
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.52, 0.012),
                   ncol=2, frameon=False, fontsize=8, columnspacing=1.4, handlelength=2.3)
        stem = output / f"{key}_loglog"
        fig.savefig(stem.with_suffix(".pdf"), backend="pgf")
        plt.close(fig)
        subprocess.run(["pdftocairo", "-png", "-singlefile", "-r", "1200",
                        str(stem.with_suffix(".pdf")), str(stem)], check=True)

    save_records(output / "median_intervals.csv", interval_records)
    with (output / "slopes.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["estimator", "observed_log_slope", "bootstrap_2.5%", "bootstrap_97.5%"])
        for key, (slope, interval) in summaries.items():
            writer.writerow([key, slope, *interval])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--reps", type=int, default=24)
    parser.add_argument("--test-power", type=int, default=11)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--discretization-reference", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trial_path = args.output / "trials.csv"
    if args.plot_only:
        with trial_path.open(newline="") as file:
            rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]
    else:
        if len(args.sizes) < 2 or any(n < 8 or n % 2 for n in args.sizes):
            parser.error("provide at least two even source sample sizes of at least eight")
        jobs = [(n, rep, args.test_power) for n in sorted(set(args.sizes)) for rep in range(args.reps)]
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool, trial_path.open("w", newline="") as file:
            for row in pool.map(run_trial, jobs):
                if not rows:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                rows.append(row)
                if (row["replicate"] + 1) == args.reps:
                    print(f"Completed n={row['n']}, N={row['steps']}", flush=True)
    make_plots(rows, args.output, not args.discretization_reference)


if __name__ == "__main__":
    main()
