"""Empirical-coupling WPT over the manuscript's five ambient dimensions."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from empirical import empirical_wpt
from geometry import evaluation_points, l2_error, map_points, population_error, unit_samples, wpt_truth
from sweep_periodic_kernel import fit_gradient

DIMS = (2, 4, 8, 12, 16)
SIZES = (64, 128, 256, 512, 1024, 2048, 4096)
TAU = 19
S = TAU - 1
SEED = 202612081
TEST_POWER = 12


@lru_cache(maxsize=8)
def score_rule(d, power=TEST_POWER, scramble=918):
    query = evaluation_points(power, d, seed=scramble)
    return query, wpt_truth(query)


def fit_trial(d, n, replicate):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, d, n, replicate]))
    x = unit_samples(rng, n, d)
    y = map_points(unit_samples(rng, n // 2, d))
    steps = max(2, round(1.5 * n ** (S / (5*S + 2*d))))
    paths = 2 * (len(y) // steps)
    ridge = 0.1 * paths ** (-2*S / (2*S + d))
    field = empirical_wpt(x, y, steps, rng, ridge_factor=0.1, s=S, projector=fit_gradient)
    return field, steps, paths, ridge


def trial(job):
    d, n, replicate = job
    with threadpool_limits(limits=1):
        field, steps, paths, ridge = fit_trial(d, n, replicate)
        query, truth = score_rule(d)
        error = l2_error(field(query), truth)
    return dict(d=d, n=n, replicate=replicate, method="empirical", l2_error=error,
                steps=steps, target_n=n//2, tau=TAU, matern_p=TAU-d//2, length=0.5,
                paths_per_step=paths, ridge=ridge, population_l2_error=population_error(d, steps),
                seed=SEED, evaluation_points=len(query))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "dimension_sweep")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reps", type=int, default=24)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = parser.parse_args()
    if min(args.reps,args.workers) < 1 or any(n < 16 or n % 2 for n in args.sizes):
        parser.error("use positive replicate and worker counts and even sample sizes of at least 16")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "torus_trials.csv"
    draft = path.with_suffix(".partial.csv")
    jobs = [(d,n,r) for n in sorted(set(args.sizes)) for r in range(args.reps) for d in DIMS]
    # Only publish a complete table, keeping prior results if interrupted.
    with ProcessPoolExecutor(max_workers=args.workers) as pool, draft.open("w",newline="") as file:
        writer = None
        for count, row in enumerate(pool.map(trial, jobs), 1):
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            if count % (len(DIMS)*args.reps) == 0 or count % 40 == 0:
                print(f"Saved {count}/{len(jobs)} fits (n={row['n']})",flush=True)
    draft.replace(path)


if __name__ == "__main__":
    main()
