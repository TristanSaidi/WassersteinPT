"""Run or resume the Gaussian WPT bootstrap coverage experiment."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.wpt import as_vector, bootstrap_ci, param_names, random_design
from .report import HERE, make_report, write_csv


@dataclass(frozen=True)
class StudyConfig:
    d: int = 2
    sample_sizes: tuple[int, ...] = (250, 500, 1000, 2000)
    n_sim: int = 2000
    n_boot: int = 1000
    level: float = 0.95
    method: str = "basic"
    design_seed: int = 0
    seed: int = 31415
    workers: int = 1

    def __post_init__(self):
        if self.d < 1 or not self.sample_sizes or min(self.sample_sizes) <= self.d:
            raise ValueError("Require d >= 1 and each sample size greater than d")
        if len(set(self.sample_sizes)) != len(self.sample_sizes):
            raise ValueError("Each sample size must be unique")
        if self.n_sim < 2 or self.n_boot < 2 or self.workers < 1:
            raise ValueError("Use at least two replications, two resamples and one worker")
        if not 0 < self.level < 1 or self.method not in ("basic", "percentile"):
            raise ValueError("Specify a level in (0, 1) and basic or percentile intervals")


def _replicate(task):
    design, n, cfg, seed = task
    rng = np.random.default_rng(seed)
    samples = design.sample(n, rng)
    start = time.perf_counter()
    result = bootstrap_ci(*samples, cfg.n_boot, cfg.level, rng, method=cfg.method)
    return (*result, time.perf_counter() - start)


def _size(cfg, design, n, seed, truth):
    start = time.perf_counter()
    tasks = ((design, n, cfg, child) for child in seed.spawn(cfg.n_sim))
    if cfg.workers == 1:
        with threadpool_limits(limits=1):
            results = list(map(_replicate, tasks))
    else:
        with ProcessPoolExecutor(cfg.workers, initializer=threadpool_limits, initargs=(1,)) as pool:
            results = list(pool.map(_replicate, tasks, chunksize=max(1, min(10, cfg.n_sim // cfg.workers))))

    est, lo, hi, se, seconds = (np.asarray(x) for x in zip(*results))
    wall = time.perf_counter() - start
    stats = dict(bias=est.mean(axis=0) - truth,
                 rmse=np.sqrt(((est - truth)**2).mean(axis=0)),
                 emp_se=est.std(axis=0, ddof=1), boot_se=se.mean(axis=0),
                 coverage=((lo <= truth) & (truth <= hi)).mean(axis=0),
                 ci_length=(hi - lo).mean(axis=0))
    rows = [dict(n=n, param=name, truth=truth[i], **{key: val[i] for key, val in stats.items()})
            for i, name in enumerate(param_names(cfg.d))]
    timing = dict(d=cfg.d, n=n, n_boot=cfg.n_boot, mean_s=seconds.mean(),
                  sd_s=seconds.std(ddof=1), median_s=np.median(seconds),
                  wall_s=wall, workers=cfg.workers)
    return rows, timing


def run_study(cfg, directory):
    """Keep the archive's seed order and checkpoint each complete sample size."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    design = random_design(cfg.d, np.random.default_rng(cfg.design_seed))
    truth = as_vector(design.truth())
    config = out / "config.json"
    settings = asdict(cfg)
    settings.pop("workers")  # worker counts are recorded in timing.csv
    metadata = json.dumps(settings, indent=2)
    if config.exists():
        if json.loads(config.read_text()) != json.loads(metadata):
            raise ValueError(f"Different study settings in {out}. Choose a new output directory.")
    elif any(out.iterdir()):
        raise ValueError(f"Refusing to overwrite existing results in {out}")
    else:
        config.write_text(metadata + "\n")

    rows, timings = [], []
    seeds = np.random.SeedSequence(cfg.seed).spawn(len(cfg.sample_sizes))
    for n, seed in zip(cfg.sample_sizes, seeds):
        checkpoint = out / f"checkpoint_n{n}.json"
        if checkpoint.exists():
            batch, timing = json.loads(checkpoint.read_text())
        else:
            print(f"d={cfg.d} n={n}  {cfg.n_sim} replications × {cfg.n_boot} resamples", flush=True)
            batch, timing = _size(cfg, design, n, seed, truth)
            tmp = checkpoint.with_suffix(".tmp")
            tmp.write_text(json.dumps([batch, timing], allow_nan=False))
            tmp.replace(checkpoint)
        rows.extend(batch)
        timings.append(timing)
    write_csv(out / "summary.csv", rows)
    write_csv(out / "timing.csv", timings)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", type=int, nargs="+", default=[StudyConfig.d])
    parser.add_argument("--sizes", type=int, nargs="+", default=StudyConfig.sample_sizes)
    parser.add_argument("--n-sim", type=int, default=StudyConfig.n_sim)
    parser.add_argument("--n-boot", type=int, default=StudyConfig.n_boot)
    parser.add_argument("--level", type=float, default=StudyConfig.level)
    parser.add_argument("--method", choices=["basic", "percentile"], default=StudyConfig.method)
    parser.add_argument("--seed", type=int, default=StudyConfig.seed)
    parser.add_argument("--design-seed", type=int, default=StudyConfig.design_seed)
    parser.add_argument("--workers", type=int, default=StudyConfig.workers)
    parser.add_argument("--out", type=Path, default=HERE / "output" / "run")
    args = parser.parse_args()
    for d in args.dims:
        cfg = StudyConfig(d=d, sample_sizes=tuple(args.sizes), n_sim=args.n_sim,
                          n_boot=args.n_boot, level=args.level, method=args.method,
                          seed=args.seed, design_seed=args.design_seed, workers=args.workers)
        run_study(cfg, args.out / f"coverage_d{d}")
    make_report(args.out, args.dims, args.out)


if __name__ == "__main__":
    main()
