# Wasserstein parallel transport

The [WPT package](src/wpt/transport.py) exposes `empirical_wpt` and `project`. The [asymptotics study](scripts/asymptotics/README.md) includes the log-log scripts, saved trials and [four-page report](scripts/asymptotics/doubling/wasserstein_2048_to_65536.pdf). The [Gaussian inference study](scripts/inference/README.md) includes bootstrap confidence intervals, a reproducible simulation driver and [coverage results](scripts/inference/results/bw_coverage.pdf).

## Quick start

Run from the repository root with Python 3.12, Make and a C++17 compiler. The study has a separate set of Python pins from the notebook environment in `requirements.txt`.

```sh
python3.12 -m venv .venv-asymptotics
source .venv-asymptotics/bin/activate
python -m pip install -r scripts/asymptotics/requirements.txt
make -C src/wpt
python -m unittest discover -s tests -v
```

On subsequent runs, activate the environment with `source .venv-asymptotics/bin/activate`. The built libraries are local to the machine. Apple Clang builds a serial kernel by default. Linux builds use OpenMP. Pass `OPENMP=` to Make to build without it. The solver uses the packed implementation on AVX-512 CPUs and the double-precision kernel elsewhere. Large sweeps run faster with AVX-512 and OpenMP.

## Using WPT

```python
import numpy as np
from src.wpt import empirical_wpt, project

rng = np.random.default_rng(17)
source = rng.uniform(-0.5, 0.5, (128, 2))
target = rng.uniform(-0.5, 0.5, (128, 2))
velocity = source[:, ::-1]

initial_field = project(source, velocity)
endpoint_field = empirical_wpt(source, target, velocity, rng=42)
transported = endpoint_field(target)
```

Both functions return callable vector fields. The supported dimensions are 2, 4, 8, 12 and 16. Points lie in the Euclidean unit ball by default. Use `periodic=True` for the unit flat torus. Empirical WPT takes two equally weighted samples of the same size, with at least two points each. A one-to-one squared-cost assignment transfers one velocity to each target. Its initial velocity may be a function or an array aligned with the source.

## Rebuild the log-log plots

With the study environment active and pdfLaTeX with PGF installed, run the following from the repository root.

```sh
python scripts/asymptotics/doubling/report.py
```

The report and summary CSVs go to `scripts/asymptotics/output/`. This command uses the archived trials and requires no native build. See the [study guide](scripts/asymptotics/README.md) to replay trials or fit new ones.

## Gaussian inference

The Gaussian estimator uses NumPy and SciPy. It works in the study environment without building the native libraries.

```python
from src.wpt import bootstrap_ci, estimate, param_names

# x0 and x1 are control samples before and after, x2 is the baseline treated sample.
fit = estimate(x0, x1, x2)
predicted_points = fit.map(x2)
theta, lower, upper, se = bootstrap_ci(x0, x1, x2, n_boot=1000, rng=42)
names = param_names(x0.shape[1])
```

Run `python -m scripts.inference.report` to rebuild the archived coverage figure. See the [inference guide](scripts/inference/README.md) for a small simulation and the full study settings.

## Single-cell forecasts

The [single-cell study](scripts/single_cell/README.md) reproduces the organoid and microglia tables and UMAPs. It uses the [weighted Matérn projector](src/wpt/matern.py) with the transport loop in `src.cf_recon`. Both the study and the exploratory notebooks now compute $W_2$ using squared Euclidean costs. The [summary](scripts/single_cell/results/summary.csv) separates the three-draw medians from the larger single draw.

## Notebook API

Empirical transport in `src.pt` uses a Gaussian RKHS gradient with random Fourier features when `project=True`. The function `project_tan` now calls the same projector as `project_tan_rkhs`. The graph Laplacian projection and its tuning options have been removed. Set `project=False` to transport without projection. Use `project_args={"seed": 42, "n_rff": 1000}` to fix the random features.

The Gaussian notebooks can continue to use `src.geom.log_map_gaussian` and `src.pt.BrenierGaussian`. The default integrator for that class is Euler. Pass `method="dop853"` to its `parallel_transport` method to use the adaptive inference solver.
