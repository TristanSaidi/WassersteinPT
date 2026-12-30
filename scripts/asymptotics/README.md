# Log-log convergence experiments

The [four-page report](doubling/wasserstein_2048_to_65536.pdf) covers RKHS tangent projection and empirical Wasserstein parallel transport in Euclidean space and on the flat torus. The [projection report](doubling/rkhs_tangent_projection_2048_to_65536.pdf) contains the first two panels of the study, one per page. The [earlier report](wasserstein_convergence.pdf) includes the torus extension to 50,000 points.

The main study uses six sample sizes that double from 2,048 to 65,536 and dimensions 2, 4, 8, 12 and 16. Each transport trial draws $n$ independent observations from each distribution and computes a one-to-one assignment. Each median uses trials 0 through 3. The bootstrap intervals describe variability across these four trials and should be treated as approximate. See [methods](doubling/methods.md) for the design, ridge schedule, reference rates and solver checks.

## Rebuild the reports

Use the Python environment from the [repository setup](../../README.md). Run the commands below from the repository root. Rendering requires pdfLaTeX with PGF, amsmath, amssymb, booktabs, fancyhdr, geometry, hyperref and xcolor. The standalone PNG exports in the older plotting scripts also use pdftocairo.

```sh
python scripts/asymptotics/doubling/report.py
python scripts/asymptotics/doubling/report.py --projection-only
python scripts/asymptotics/convergence_report.py
```

The reports go into `scripts/asymptotics/output/`. The first command also writes `trials.csv`, `medians.csv` and `slopes.csv`. Use `--output-dir` with `doubling/report.py` to select another directory. The plots use saved measurements, so no solver build or new fitting is required.

## Manuscript figures

Run `python scripts/asymptotics/doubling/report.py --manuscript` to write `loglog_rkhs.pdf` and `loglog_wpt.pdf` in `scripts/asymptotics/output/`. Each figure puts the Euclidean and flat-torus experiments in two aligned rows. Columns show dimensions 2, 4, 8, 12 and 16 with shared log scales. The data and reference curves come from the same sweep as the four-page report.

## Replay a small experiment

```sh
make -C src/wpt
python scripts/asymptotics/doubling/experiment.py --replay --sizes 2048 --dims 2 --reps 0 --threads 1
```

This runs four fits. Each WPT replay compares the native solver with the smaller sweep’s dense SciPy assignment and projection implementation. The `change` column in `output/equal_replay.csv` gives the difference from each archived score. Omitting `--dims 2` repeats the check across all five dimensions. Select a fresh `--output` file to repeat completed work. Use `--cache` to change the default coupling cache at `output/plans/`.

## Rerun the main grid

```sh
python scripts/asymptotics/doubling/experiment.py --reps 0 1 2 3
python scripts/asymptotics/doubling/report.py --fits scripts/asymptotics/output/equal_fits.csv
```

This is a large computation. The original packed implementation used about 15 GiB for the largest fits. The driver writes `output/equal_fits.csv`. It reuses only standalone projection measurements at 2,048 and 4,096 points plus three larger torus projection conditions in dimension 16. Every transport trial uses a square assignment. The plan cache and checkpoint checks keep earlier two-to-one runs out of these figures. Use `--kinds rkhs` or `--kinds wpt` to run one estimator. The report requires both estimators and a complete grid. By default the report reads the bundled [checkpoint](doubling/fits.csv).

## Code and records

- The [experiment driver](doubling/experiment.py) builds the training designs and evaluates errors. It uses the shared [transport](../../src/wpt/transport.py), [RKHS solver](../../src/wpt/solve.py), [native kernel](../../src/wpt/kernel.cpp) and [one-to-one assignment](../../src/wpt/assignment.cpp).
- The [Euclidean](sweep_geometry.py) and [torus](torus/geometry.py) modules define the population benchmarks. The earlier SciPy solvers are in [sweep_kernel.py](sweep_kernel.py) and [sweep_periodic_kernel.py](torus/sweep_periodic_kernel.py).
- The [480 trial records](doubling/trials.csv), [120 medians](doubling/medians.csv) and [20 slopes](doubling/slopes.csv) include both estimators. Filter on `kind=rkhs` for projection. Only replicates 0 through 3 enter the report.
- The [earlier torus extension](torus/projection_diagnosis/50k_methods.md) has a separate 16-dimensional kernel and driver.
