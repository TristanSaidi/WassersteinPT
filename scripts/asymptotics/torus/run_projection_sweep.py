"""Standalone periodic RKHS projection with a known Helmholtz decomposition.

Run with OPENBLAS_NUM_THREADS=1 python torus/run_projection_sweep.py.
Uses the same source samples, kernel, and scoring points as the torus WPT sweep.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from geometry import evaluation_points, l2_error, projection_input, unit_samples, wpt_initial
from run_torus_sweep import DIMS, SIZES, SEED, TAU, S, TEST_POWER
from sweep_periodic_kernel import fit_gradient

OUTPUT = Path(__file__).resolve().parent / "dimension_sweep" / "projection_trials.csv"


@lru_cache(maxsize=len(DIMS))
def score_rule(d):
    x = evaluation_points(TEST_POWER, d)
    return x, wpt_initial(x)


def trial(job):
    d, n, replicate = job
    with threadpool_limits(limits=1):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, d, n, replicate]))
        x = unit_samples(rng, n, d)
        ridge = 0.1 * n ** (-2 * S / (2 * S + d))
        model = fit_gradient(x, projection_input(x), ridge)
        query, truth = score_rule(d)
        error = l2_error(model(query), truth)
    return dict(d=d, n=n, replicate=replicate, tau=TAU, s=S, length=0.5,
                matern_p=TAU-d//2, seed=SEED, rotation_scale=0.8,
                rkhs_lambda=ridge, evaluation_points=len(query),
                relative_residual=model.relative_residual, rkhs_l2_error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count.")
    complete = set()
    if OUTPUT.exists():
        with OUTPUT.open(newline="") as f:
            for row in csv.DictReader(f):
                d, n, rep = (int(row[k]) for k in ("d", "n", "replicate"))
                if ((d, n, rep) in complete or d not in DIMS or n not in SIZES or rep not in range(24)
                        or int(row["tau"]) != TAU or int(row["s"]) != S or int(row["seed"]) != SEED
                        or float(row["rotation_scale"]) != 0.8 or float(row["length"]) != 0.5
                        or int(row["evaluation_points"]) != 2**TEST_POWER
                        or not np.isfinite(float(row["rkhs_l2_error"]))):
                    raise ValueError(f"Incompatible checkpoint at {(d, n, rep)}.")
                complete.add((d, n, rep))
    jobs = [(d, n, r) for r in range(24) for n in SIZES for d in DIMS
            if (d, n, r) not in complete]
    if not jobs:
        return
    count = len(complete)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, OUTPUT.open("a", newline="") as f:
        futures = [pool.submit(trial, job) for job in jobs]
        writer = None
        for future in as_completed(futures):
            row = future.result()
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                if f.tell() == 0:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            count += 1
            if count % 35 == 0:
                print(f"{count} of {24*len(SIZES)*len(DIMS)} fits complete", flush=True)


if __name__ == "__main__":
    main()
