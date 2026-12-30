# Single-cell forecasts

The manuscript compares Matérn RKHS WPT with mean shift for Kanton organoids and Tansley microglia. The microglia experiments also include a day-3 carry-forward baseline. [Summary by dimension and time](results/summary.csv) · [Individual scores](results/scores.csv) · [Sample counts and row hashes](results/draws.csv) · [Projection diagnostics](results/fits.csv)

## Rebuild Tables 2–3 and Figures 6–7 from saved results

Run from the repository root in the [study environment](../../README.md#quick-start). The table generator reads the individual scores. The plotting command reuses saved two-dimensional coordinates. Neither command requires the source expression data.

```sh
mkdir -p scripts/single_cell/output
cp scripts/single_cell/results/scores.csv scripts/single_cell/results/*_umap.npz scripts/single_cell/output/
python -m scripts.single_cell.report
python -m scripts.single_cell.figures --redraw
```

The output directory contains a summary CSV, six LaTeX tabular blocks (three for each cap), and the manuscript figures `kanton_imputed.png` and `tansley_imputed.png`. The 5,120-cell tables report the median of three scores per method. The 2,048-cell tables are a separate check on a subset of the first draw. Bold marks the minimum before rounding within each PC count and time.

## Rerun from the prepared PCs

The [study driver](study.py) reads three archives of standardized arrays from `WPT_bundle.zip` or the extracted `WPT/scRNA-seq/` directory and checks their SHA-256 digests. It reads only the PC arrays. It executes no code from the archive. The inputs are not included in this repository.

- [Kanton et al.](https://doi.org/10.1038/s41586-019-1654-9) (E-MTAB-7552) supply the organoid counts. The bundle's `kanton/clouds.npz` uses 58,993 chimpanzee and 90,576 human cells in a pooled PCA. The early, middle and late bins follow the analysis notebook, including the reassignment of chimpanzee day 89 to the middle bin.
- [Tansley et al.](https://doi.org/10.1038/s41467-022-28473-8) (GSE162807) supply the mouse microglia counts. The bundle's `tansley/Sham.npz` and `tansley/SNI.npz` use a reconstructed pooled PCA of 189,533 retained cells from the 28 deposited mouse matrices. This reconstruction omits Seurat reference integration. The fitted AnnData file used by the historical notebook was unavailable, so its PC coordinates could not be compared directly.

The PCA and coordinatewise standard deviations were estimated across groups and time points before thinning. The prediction step sees only the three donor clouds and the initial target cloud. Observed target follow-ups enter the score and visualization. The other Kanton and Tansley notebooks in this repository are exploratory analyses with different forecasting settings.

The following commands reproduce the two Python 3.12 environments used for the run. The native equal-weight solver is unnecessary here.

```sh
python3.12 -m venv scripts/single_cell/output/transport
PY=scripts/single_cell/output/transport/bin/python
"$PY" -m pip install -r scripts/asymptotics/requirements.txt POT==0.9.6.post1
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -m scripts.single_cell.study /path/to/WPT_bundle.zip --workers 2 --resume
"$PY" -m scripts.single_cell.report

python3.12 -m venv scripts/single_cell/output/layout
UMAP_PY=scripts/single_cell/output/layout/bin/python
"$UMAP_PY" -m pip install numpy==2.2.6 scipy==1.15.3 matplotlib==3.10.8 umap-learn==0.5.11 scikit-learn==1.7.2 numba==0.63.1 pynndescent==0.8.2
NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$UMAP_PY" -m scripts.single_cell.figures
```

Each completed forecast leaves a checkpoint in `output/cases/`. Use the same command after an interruption. The driver verifies the input clouds and code before reusing a checkpoint. Two workers keep memory use down on the 24 GB Mac. With other memory-intensive applications running, use `--workers 1`.

## Design and scoring

For each condition, a group of size $n$ contributes $\mathrm{round}(n C/N)$ cells without replacement, where $N$ is the largest of the six group sizes. The primary cap $C=5120$ uses seeds 42, 43 and 44. The $C=2048$ check takes a shorter prefix of each seed-42 permutation. All methods and PC counts use identical rows per draw. Variation across seeds measures sensitivity to subsampling. These draws share biological donors.

- Matérn WPT calls [reconstruct_cf](../../src/cf_recon.py) with two transport substeps per interval and a [weighted gradient fit](../../src/wpt/matern.py) at each substep. The normalized kernel has Sobolev order 19 and length 0.5 in units of the weighted root mean square radius. With normalized masses $w_i$, the ridge is $0.1 n_{\rm eff}^{-36/(36+d)}$, where $n_{\rm eff}=1/\sum_i w_i^2$ and $d$ counts PCs. The fit uses the full kernel, with a direct or preconditioned iterative solve.
- In Kanton, mean shift translates the early human cloud by the cumulative change in the chimpanzee mean. In Tansley, it translates the contemporaneous female cloud by the initial male minus female mean. Carry-forward reuses the day-3 male cloud within the same condition.
- Each score is the square root of the minimum transport cost with **squared** Euclidean distances and the predicted masses. Earlier notebook versions took the square root of an ordinary Euclidean transport cost, which gives $\sqrt{W_1}$. Both notebooks now use squared costs.
- The figures use 15 PCs on the primary seed-42 sample. Each condition has a single joint UMAP of observed and forecast points, with 30 neighbors, minimum distance 0.3 and seed 42. The common initial target is embedded once and displayed in both rows. The 2D coordinates are for visualization only.
