# Larger-sample convergence study

The four experiments cover dimensions 2, 4, 8, 12 and 16 at six sample sizes (2,048, 4,096, 8,192, 16,384, 32,768 and 65,536). Every plotted point uses replicates 0 through 3. Each WPT trial uses $n$ independent source observations and $n$ independent target observations. All 240 WPT trials were fit with this design. Standalone projection depends only on the source sample, so the original measurements are retained.

## Design

* The Euclidean experiments use uniform ellipsoids with paired semiaxes and the same closed-form gradient, divergence-free component and transport field as the original experiments. The torus experiments use Haar probability on the unit torus, the periodic input $g+0.8Jg$ and the original coordinatewise sinusoidal transport map. The analytic answers are in [Euclidean geometry](../sweep_geometry.py) and [torus geometry](../torus/geometry.py).
* Every design uses NumPy's default generator with a seed sequence of the domain seed, dimension, source count and replicate, in that order. The seeds are 20261208 for the ellipsoids and 202612081 for the torus. The source observations are shared within each domain between the standalone and transport experiments. The training designs are independent across sizes. Errors are unsquared $L^2$ norms evaluated on the original fixed, independent scrambled Sobol rules (seed 918, 2,048 points for the ellipsoids and 4,096 for the torus).
* The potential kernel is Matérn with length 0.5 and smoothness parameter $19-d/2$. The torus uses the original circle embedding. Standalone projection uses all source points with ridge $0.1n^{-36/(36+d)}$.
* For WPT, a one-to-one assignment minimizes total squared distance between the samples. The torus cost uses shortest periodic displacements. The $n$ matched paths are randomly partitioned into $N=\max(2,\operatorname{round}(1.5n^{18/(90+2d)}))$ disjoint blocks of $m=\lfloor n/N\rfloor$ paths, leaving fewer than $N$ paths unused. Each step fits a gradient field on its block with ridge $0.1m^{-36/(36+d)}$. Every endpoint receives one velocity. All steps share the same empirical plan.
* The projection reference is $-18/(36+d)$. The WPT comparison is $-18/(90+2d)$, the manuscript's rate for the wavelet plug-in construction on the torus with independent blocks. All WPT simulations use empirical couplings. The dashed guides start at the first observed median. The WPT population curve uses exact population maps and projections with the same step counts.

## Numerical implementation

A dense double-precision cost matrix at 65,536 observations per distribution would require 32 GiB. The [auction solver](../../../src/wpt/assignment.cpp) stores a shortlist of targets per source. It computes costs in small blocks, checks every source–target pair against the dual prices, and expands the lists as needed. The returned source indices must form a permutation. The CSV records the gap between the mean primal cost and a feasible dual bound. Each plan must pass a maximum row reduced-cost gap of $2.2\times10^{-12}$ up to floating-point error. The cost shifts are sums of row and column potentials and preserve the minimizing assignment.

Every RKHS solve uses the full set of centers. On AVX-512 CPUs the inner iteration stores symmetric tiles of the two Hessian factors in single precision, encoding the ratio of the two factors in 16 bits at 65,536 points. On Apple silicon, inner iterations and residual checks both use the double-precision operator. Each fit uses a Fourier, polynomial or landmark preconditioner. Each refinement evaluates the full residual in double precision with cubic interpolation of the original Matérn radial factors on 8,192 subintervals. New solves require relative normal-equation residuals below $5\times10^{-6}$ for standalone fits and $10^{-5}$ for each WPT projection. These are solver tolerances. The [replays](replays.csv) compare replicate 0 at 2,048 points to the smaller sweep in each dimension and domain. For WPT that sweep uses SciPy’s dense linear assignment solver.

The six-point and three-point slopes use unweighted least squares on log medians versus log sample size per distribution. The final doubling slope equals the log base two ratio of its two medians. Each pointwise and slope interval uses the 2.5th and 97.5th percentiles of 4,000 bootstrap samples, resampling the four trials independently within size. Intervals condition on the integration rule. With four trials, individual interval endpoints are sensitive to the sampled designs.

## Reproduction

Run from the repository root with the [study environment](../../../README.md) active. These commands run the equal-size trials and combine them with archived standalone fits. For the largest runs, use a CPU with AVX-512 and OpenMP and run one large fit at a time. Without AVX-512 the solver also uses its double-precision residual operator for inner iterations.

~~~sh
make -C src/wpt
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python scripts/asymptotics/doubling/experiment.py --reps 0 1 2 3
OPENBLAS_NUM_THREADS=1 python scripts/asymptotics/doubling/report.py --fits scripts/asymptotics/output/equal_fits.csv
~~~

See the [study guide](../README.md) for a short replay or to rebuild the reports directly from the bundled measurements.

The [trial records](trials.csv) include the source of each observation. The [point estimates](medians.csv) and [slope estimates](slopes.csv) include intervals. In the slope file, early uses 2,048 through 8,192, late uses 16,384 through 65,536, and last uses the final doubling. [Four-page report](wasserstein_2048_to_65536.pdf)
