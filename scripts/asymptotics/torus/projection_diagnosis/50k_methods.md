# Torus projection through 50,000 samples

The extension uses the uniform law on the unit flat torus in dimension 16. There are eight independent training designs at each of 25,000, 32,768 and 50,000 observations. The design generator uses NumPy's `SeedSequence([202612081, 16, n, replicate])` with replicates 0 through 7. The input is the original gradient field plus 0.8 times its blockwise 90-degree rotation. Its population projection is the gradient field. The estimator uses the original periodic Matérn kernel, Sobolev order 19, length scale 0.5 and ridge $0.1n^{-36/52}$. For every fit, the reported error is the square root of the average squared vector error at the same 4,096 independently generated scrambled Sobol points (scramble seed 918).

## Reproduce the fits and report

Run from `scripts/asymptotics/` with the study Python environment active. The packed AVX-512 backend stores about 10 GB of radial coefficients for a 50,000-sample fit. On other CPUs the solver uses the double-precision kernel for every iteration. Add `-fopenmp` to the compiler command for a compiler with OpenMP support. Use `--sizes 128 --replicates 0` with a separate output file for a quick check.

~~~sh
mkdir -p output
c++ -O3 -march=native -std=c++17 -fPIC -shared torus/packed_torus_kernel.cpp -o output/torus.so
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python torus/run_projection_50k.py --backend output/torus.so --sizes 25000 32768 50000 --replicates 0 1 2 3 4 5 6 7 --threads 4 --output output/through_50k_trials.csv
python convergence_report.py
~~~

The driver checkpoints new fits under `output/`. The plotting script reads the archived trials in `torus/projection_diagnosis/`. The scripts `torus/projection_effective_dimension.py` and `torus/enclose_projection_spectrum.py` regenerate the archived spectrum and enclosure tables.

## Numerical checks

The fit solves the full gradient-kernel normal equations $(G+n\lambda I)\alpha=y$. The inner conjugate-gradient products use symmetric tiles, single-precision radial coefficients and Fourier preconditioning. Each refinement recomputes the full residual with double-precision coefficients and accumulation. The evaluation rule uses the original Bessel-function kernel code. Replaying one archived trial each at 4,096 and 16,384 samples gave absolute changes in held-out error below $6\times10^{-11}$. [Replays](through_50k_replays.csv)

The solve tabulates the two radial factors with cubics on 8,192 intervals in squared chord distance. The fourth-derivative interpolation bound gives a per-block operator-norm allowance below $1.0\times10^{-13}$. The CSV gives both the full recomputed relative residual and the additional relative allowance for this interpolation. For the first 32,768- and 50,000-sample fits the allowance uses the conservative coefficient bound $(1+r)/(n(\lambda-\epsilon))$ relative to the response norm, where $r$ is the recomputed residual and $\epsilon$ bounds the per-block error. All other fits use the measured coefficient norm and have an independent residual check on 64 training sites using the original Bessel evaluation. Those two initial fits have an empty field for this optional site check. [Trial-level results](through_50k_trials.csv)

There is also a bound in the units of the plotted error. If $e$ is the normal-equation residual vector, the RKHS norm of the field error introduced by the solve is at most $\|e\|/(2\sqrt{n\lambda})$. This follows from $\max_{u\ge0}u/(u+n\lambda)^2=1/(4n\lambda)$. Here $G(x,x)=4.4I$ and $\|y\|/\sqrt n\le\sqrt{2(1+0.8^2)}$. At the smallest ridge used (50,000 samples), a relative residual of $2\times10^{-8}$ therefore changes the held-out root-mean-square error by at most $5.1\times10^{-6}$.

## Rates and intervals

Page 5 uses the first eight training replicates at each earlier size so that the same number enters each median. The fitted slope is unweighted least squares of the four log medians on the actual log sample sizes from 16,384 to 50,000. A separate slope uses the exact 25,000-to-50,000 doubling. Each adjacent slope also uses its actual log-size ratio. Pointwise 95% percentile intervals use 4,000 resamples with replacement across the eight training trials, independently within each size, with bootstrap seed 18052. The intervals condition on the shared integration points. The reference exponent is $-18/52$ for unsquared error, and its plotted intercept is the 16,384-sample median. Page 6 uses the spectrum of the benchmark kernel to examine the covariance step in the proof. [Combined report](../../wasserstein_convergence.pdf)

A distribution-free check uses the observed minimum and maximum at each end of the doubling. For eight independent trials, the probability that a population median falls outside this range is at most $2/2^8$ at each size. A union bound gives at least 98.4% coverage for the slope between the two population medians, conditional on the integration rule. Combining the smallest 50,000-sample error with the largest 25,000-sample error, and vice versa, gives the outward-rounded interval $[-0.229, -0.200]$.
