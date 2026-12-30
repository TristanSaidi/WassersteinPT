"""Monte Carlo dimension sweep for tangent projection and empirical WPT.

Run this module from the folder containing the other study modules.
Completed trials are checkpointed. Use a new output folder to change the
integration rule or the experimental parameters.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from sweep_geometry import (
    axes, evaluation_ball, population_error, projection_input, projection_truth,
    unit_ball_samples, wpt_initial, wpt_truth,
)
from sweep_kernel import fit, predict
from wpt_rates import empirical_coupling, l2_error

TAU = 19
S = TAU - 1
LENGTH = 0.5
RIDGE_FACTOR = 0.1
STEPS_FACTOR = 1.5
SEED = 20261208
DIMENSIONS = (2, 4, 8, 12, 16)
SIZES = (64, 128, 256, 512, 1024, 2048, 4096)


def fit_transport(source, target, steps, rng, p, ridge_exponent):
    """Propagate along the exact discrete coupling and project at every step."""
    d = source.shape[1]
    matched = empirical_coupling(source, target)
    groups_per_step = len(target) // steps
    blocks = rng.permutation(len(target))[: steps * groups_per_step].reshape(steps, -1)
    m = 2 * groups_per_step
    ridge = RIDGE_FACTOR * m ** (-ridge_exponent)
    model = None
    for step, block in enumerate(blocks):
        starts = source[matched[block].ravel()]
        ends = target[block].repeat(2, axis=0)
        displacements = ends - starts
        previous = starts + (step / steps) * displacements
        values = wpt_initial(previous) if step == 0 else predict(model, previous)
        if step + 1 == steps:
            # Each physical target receives two incoming equal masses. Their
            # conditional mean has the same weight at every distinct target.
            centers = target[block]
            values = values.reshape(-1, 2, d).mean(axis=1)
        else:
            centers = starts + ((step + 1) / steps) * displacements
        model = fit(centers, values, ridge, p, length=LENGTH)
    return model, m, ridge


def run_trial(job):
    d, n, replicate, test_power = job
    with threadpool_limits(limits=1):
        seed = np.random.SeedSequence([SEED, d, n, replicate])
        rng = np.random.default_rng(seed)
        start, end = axes(d)
        source = unit_ball_samples(rng, n, d) * start
        target = unit_ball_samples(rng, n // 2, d) * end
        test = evaluation_ball(test_power, d)
        p = TAU - d // 2
        ridge_exponent = 2 * S / (2 * S + d)
        regularization = RIDGE_FACTOR * n ** (-ridge_exponent)
        proj_model = fit(source, projection_input(source), regularization, p, length=LENGTH)
        error = l2_error(predict(proj_model, test * start), projection_truth(test * start))
        steps = max(2, round(STEPS_FACTOR * n ** (S / (5 * S + 2 * d))))
        wpt_model, m, wpt_ridge = fit_transport(source, target, steps, rng, p, ridge_exponent)
        wpt_error = l2_error(predict(wpt_model, test * end), wpt_truth(test * end))
    return {
        "d": d, "n": n, "replicate": replicate, "target_n": n // 2, "tau": TAU,
        "s": S, "matern_p": p, "length": LENGTH, "steps": steps,
        "projection_rows_per_step": m, "rkhs_lambda": regularization,
        "wpt_lambda": wpt_ridge, "test_power": test_power, "seed": SEED,
        "rkhs_l2_error": error, "wpt_l2_error": wpt_error,
        "population_l2_error": population_error(d, steps),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", type=int, nargs="+", default=DIMENSIONS)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--reps", type=int, default=24)
    parser.add_argument("--test-power", type=int, default=11)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    if not set(args.dims) <= set(DIMENSIONS) or any(n < 16 or n % 2 for n in args.sizes):
        parser.error("use study dimensions and even sample sizes of at least 16")
    if min(args.reps, args.workers, args.test_power) <= 0:
        parser.error("replicates, workers and test-power must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "trials_dimensions.csv"
    existed = path.exists() and path.stat().st_size > 0
    completed = set()
    if existed:
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                if (int(row["test_power"]) != args.test_power or int(row["tau"]) != TAU
                        or int(row["seed"]) != SEED or float(row["length"]) != LENGTH):
                    parser.error("existing data use other settings; choose a new output folder")
                completed.add(tuple(int(row[k]) for k in ("d", "n", "replicate")))
    jobs = [(d, n, r, args.test_power) for n in sorted(set(args.sizes))
            for r in range(args.reps) for d in sorted(set(args.dims))
            if (d, n, r) not in completed]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, path.open("a", newline="") as file:
        futures = [pool.submit(run_trial, job) for job in jobs]
        writer = None
        for index, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                if not existed:
                    writer.writeheader()
            writer.writerow(row)
            file.flush()
            if index % 20 == 0 or index == len(jobs):
                print(f"Saved {index}/{len(jobs)} new trials", flush=True)


if __name__ == "__main__":
    main()
