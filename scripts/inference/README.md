# Gaussian Bures–Wasserstein inference

The [coverage figure](results/bw_coverage.pdf) and [block summaries](results/blocks.csv) use the supplied WPTInference results for dimensions 2, 20 and 50. Each design uses 250, 500, 1,000 or 2,000 observations **per group**, 2,000 independent Monte Carlo replications per size, 1,000 bootstrap resamples per replication and a nominal level of 95%.

## Rebuild the figure

Run the following from the repository root in the [study environment](../../README.md#quick-start). This uses the archived summary CSVs and does not run a simulation.

```sh
python -m scripts.inference.report
```

The command writes `output/blocks.csv` and `output/bw_coverage.pdf` in this directory. Each point averages entrywise coverage within one parameter block. Vertical bars span the minimum and maximum coverage across those entries. Each symmetric matrix contributes its upper triangle, including the diagonal. The red dashed line marks the nominal level.

## Run simulations

For a quick check, run a small number of replications with two workers.

```sh
python -m scripts.inference.study --dims 2 --sizes 64 128 --n-sim 8 --n-boot 30 --workers 2 --out scripts/inference/output/check
```

For the full grid, the following command requests 24 million bootstrap fits. Choose the worker count according to available memory.

```sh
python -m scripts.inference.study --dims 2 20 50 --workers 8
```

The driver writes `summary.csv`, `timing.csv`, configuration and per-size checkpoints under `output/run/coverage_d{d}/` by default. It also writes the combined figure and block summaries under `output/run/`. A second invocation skips completed sizes. Use a different output directory for a different design, grid, seed, level or method. Worker counts can change on resume.

The defaults follow the supplied top-level driver. The design seed is 0 and the replication seed is 31415. The driver spawns a separate random stream per sample size and then per replication, in the given size order. New runs use basic intervals unless `--method percentile` is specified. Select a different nominal level with `--level`.

## Implementation and data

- [Geometry](../../src/wpt/gaussian.py) computes the Gaussian transport map and integrates the Lyapunov equation with DOP853. [Synthetic designs](../../src/wpt/synthetic.py) generate three independent samples.
- [Inference](../../src/wpt/inference.py) uses the sample covariance with denominator `n_j - 1`, as in the supplied code. Each group is resampled independently. The public `bootstrap_ci` returns four vectors in `param_names(d)` order. To use the same draws for several intervals, call `bootstrap_sample` once and then `sample.interval(level, method)` for each choice.
- [Simulation](study.py) records the translation, the linear tangent, the counterfactual mean and the counterfactual covariance. The [report](report.py) groups their scalar entries under `a`, `A`, `mean` and `cov`.
- The supplied [d = 2](results/coverage_d2/), [d = 20](results/coverage_d20/) and [d = 50](results/coverage_d50/) summaries and timings are preserved as received. The archive contains aggregate scores at one nominal level. Replication-level draws and ranks are unavailable. The archived timing files reflect the original machines and worker counts.
