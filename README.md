# Wasserstein parallel transport

The [WPT package](src/wpt/transport.py) exposes `empirical_wpt` and `project`. The [asymptotics study](scripts/asymptotics/README.md) includes the log-log scripts, saved trials and [four-page report](scripts/asymptotics/doubling/wasserstein_2048_to_65536.pdf). The existing notebooks use the original modules in `src/`, including `src.pt`.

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
target = rng.uniform(-0.5, 0.5, (64, 2))
velocity = source[:, ::-1]

initial_field = project(source, velocity)
endpoint_field = empirical_wpt(source, target, velocity, rng=42)
transported = endpoint_field(target)
```

Both functions return callable vector fields. The supported dimensions are 2, 4, 8, 12 and 16. Points lie in the Euclidean unit ball by default. Use `periodic=True` for the unit flat torus. Empirical WPT uses equal weights and two source points per target, with at least two targets. Its initial velocity may be a function or an array aligned with the source.

## Rebuild the log-log plots

With the study environment active and pdfLaTeX with PGF installed, run the following from the repository root.

```sh
python scripts/asymptotics/doubling/report.py
```

The report and summary CSVs go to `scripts/asymptotics/output/`. This command uses the archived trials and requires no native build. See the [study guide](scripts/asymptotics/README.md) to replay trials or fit new ones.
