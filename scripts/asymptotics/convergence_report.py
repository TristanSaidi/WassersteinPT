"""Build the four estimator-by-domain figures and the large-sample torus appendix."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter
import numpy as np

import sweep_plot
from torus import plot_torus
from torus.large_sample_appendix import appendix_pages

ROOT = Path(__file__).resolve().parent
DIMS = (2, 4, 8, 12, 16)
SIZES = (64, 128, 256, 512, 1024, 2048, 4096)
TARGET = ROOT / "output" / "wasserstein_convergence.pdf"


@dataclass
class Panel:
    n: np.ndarray
    median: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    slope: float
    intercept: float
    reference: float
    slope_limits: tuple
    population: np.ndarray | None


def check_grid(keys):
    expected = set(product(DIMS, SIZES, range(24)))
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("The trial file must contain all 24 replicates per dimension and size.")


def read_panels():
    data = np.genfromtxt(ROOT / "trials_dimensions.csv", delimiter=",", names=True)
    check_grid(list(zip(data["d"], data["n"], data["replicate"])))
    if not np.array_equal(data["target_n"], data["n"]):
        raise ValueError("The WPT sweep requires equal sample sizes.")
    if not np.all((data["s"] == 18) & (data["tau"] == 19)):
        raise ValueError("The ellipsoid sweep must use smoothness s=18.")
    torus_projection = np.genfromtxt(ROOT / "torus/dimension_sweep/projection_trials.csv",
                                     delimiter=",", names=True)
    check_grid(list(zip(torus_projection["d"], torus_projection["n"], torus_projection["replicate"])))
    if not np.all((torus_projection["s"] == 18) & (torus_projection["tau"] == 19)):
        raise ValueError("The torus projection sweep must use smoothness s=18.")
    panels = {"rkhs": {}, "torus_rkhs": {}, "euclidean": {}, "torus": {}}
    for key, label, trials in (("rkhs", "rkhs", data), ("rkhs", "torus_rkhs", torus_projection),
                               ("wpt", "euclidean", data)):
        for d in DIMS:
            rows = trials[trials["d"] == d]
            n, low, middle, high, slope, intercept, ref, slo, shi = sweep_plot.summarize(rows, key)
            oracle = None
            if key == "wpt":
                oracle = np.array([np.unique(rows["population_l2_error"][rows["n"] == size]).item()
                                   for size in n])
            panels[label][d] = Panel(n, middle, low, high, slope, intercept, ref, (slo, shi), oracle)

    groups = plot_torus.read_trials(ROOT / "torus/dimension_sweep/torus_trials.csv")
    check_grid([(d, n, rep) for d, sizes in groups.items() for n, reps in sizes.items() for rep in reps])
    for d, group in sorted(groups.items()):
        points, row, intercept = plot_torus.summarize(d, group)
        if any(p["tau"] != 19 for p in points):
            raise ValueError("The torus sweep must use smoothness s=18.")
        n, middle, low, high, oracle = (np.array([p[k] for p in points])
                                        for k in ("n", "median", "ci_lower", "ci_upper", "population_l2_error"))
        panels["torus"][d] = Panel(n, middle, low, high, row["fitted_slope"], intercept,
                                   row["wavelet_theorem_slope"], (row["ci_lower"], row["ci_upper"]), oracle)
    return panels


ERROR_NORMS = {
    "rkhs": r"$\Vert\widehat\Pi v-\Pi v\Vert_{L^2(\mu_0)}$",
    "torus_rkhs": r"$\Vert\widehat\Pi v-\Pi v\Vert_{L^2(\nu)}$",
    "euclidean": r"$\Vert\widehat v_N-v_1\Vert_{L^2(\mu_1)}$",
    "torus": r"$\Vert\widehat v_N-v_1\Vert_{L^2(\nu)}$",
}


def _draw_panel(ax, p, ylim, sizes, *, compact=False):
    dark, red, gray = sweep_plot.DARK_GREEN, sweep_plot.RED, sweep_plot.GRAY
    ax.set(xscale="log", yscale="log", xlim=(48,5500) if sizes == SIZES else (sizes[0]/1.28,sizes[-1]*1.28), ylim=ylim)
    n = p.n
    sweep_plot.draw_medians(ax, n, p.median, p.lower, p.upper)
    ax.plot(n, np.exp(p.intercept) * n**p.slope, ":", lw=1.45, color=dark)
    ax.plot(n, p.median[0] * (n / n[0])**p.reference, ls=(0, (4, 2.5)), lw=1.1, color=red)
    if p.population is not None:
        ax.plot(n, p.population, "-.", lw=1, color=gray)
    major_y = [m*10.**k for k in range(-5, 3) for m in (1, 2, 5)
               if ylim[0] <= m*10.**k <= ylim[1]]
    ax.set_yticks(major_y, labels=[f"${v:g}$" for v in major_y])
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    if sizes == SIZES:
        major_x = sizes[::2]
        ax.set_xticks(major_x, labels=[f"${v}$" for v in major_x])
        ax.xaxis.set_minor_locator(FixedLocator(sizes[1::2]))
    else:
        # Keep all six grid lines, but space out labels in the five-column layout.
        labels = [fr"$2^{{{int(np.log2(v))}}}$" for v in sizes]
        if compact:
            labels = [label if i in (0, 2, len(sizes) - 1) else "" for i, label in enumerate(labels)]
        ax.set_xticks(sizes, labels=labels)
        ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _legend_handles(transport):
    green, dark, red, gray = sweep_plot.GREEN, sweep_plot.DARK_GREEN, sweep_plot.RED, sweep_plot.GRAY
    handles = [
        Line2D([], [], color=green, marker="o", ms=3.6, mfc="white", lw=1, label="Median error"),
        Patch(facecolor=green, alpha=.2, label=r"Pointwise 95\% interval"),
        Line2D([], [], color=dark, ls=":", lw=1.5, label="Fitted slope"),
        Line2D([], [], color=red, ls=(0, (4, 2.5)), lw=1.2,
               label="Theorem reference" if transport else "RKHS rate bound"),
    ]
    if transport:
        handles.append(Line2D([], [], color=gray, ls="-.", lw=1, label="Population discretization"))
    return handles


def _sample_label(transport):
    return r"Observations per distribution $n$" if transport else r"Number of source observations $n$"


def plot_grid(kind, panels, outfile, ylim, *, sizes=SIZES):
    transport = kind in ("euclidean", "torus")
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(7.12, 4.86))
    fig.subplots_adjust(left=.095, right=.988, top=.94, bottom=.132, hspace=.44, wspace=.18)
    for i, (d, p) in enumerate(panels.items()):
        ax = axes.flat[i]
        _draw_panel(ax, p, ylim, sizes)
        ax.set_title(fr"$d={d}$", pad=4)
        ax.tick_params(axis="x", labelbottom=i >= 2 or sizes != SIZES)
    y_label = ("Transport error " if transport else "Projection error ") + ERROR_NORMS[kind]
    fig.text(.012, .535, y_label, rotation=90, ha="left", va="center", fontsize=10)
    fig.text(.537, .018, _sample_label(transport), ha="center", fontsize=10)
    handles = _legend_handles(transport)
    axes.flat[5].set_axis_off()
    axes.flat[5].legend(handles=handles, loc="center left", frameon=False, fontsize=8.5,
                        borderpad=0, handlelength=2.15, labelspacing=.78)
    fig.savefig(outfile, backend="pgf")
    plt.close(fig)


def plot_domains(panels, pages, outfile, ylim, *, sizes):
    """Use a common log scale and one column per dimension for both domains."""
    transport = panels[pages[0]][DIMS[0]].population is not None
    domains = (r"$\mathbb{R}^d$", r"$\mathbb{T}^d$")
    fig, axes = plt.subplots(2, len(DIMS), sharex=True, sharey=True, figsize=(7.15, 3.76))
    fig.subplots_adjust(left=.137, right=.986, top=.917, bottom=.212, hspace=.10, wspace=.13)
    for row, (page, domain) in enumerate(zip(pages, domains)):
        for col, d in enumerate(DIMS):
            ax = axes[row, col]
            _draw_panel(ax, panels[page][d], ylim, sizes, compact=True)
            if row == 0:
                ax.set_title(fr"$d={d}$", pad=4)
            ax.tick_params(which="major", length=2.3, pad=2, labelbottom=row == 1)
            ax.tick_params(which="minor", length=1.3)
        y = axes[row, 0].get_position().y0 + axes[row, 0].get_position().height / 2
        fig.text(.024, y, domain, ha="center", va="center", fontsize=14)
        fig.text(.060, y, ERROR_NORMS[page], rotation=90, ha="center", va="center", fontsize=10)
    fig.text(.56, .105, _sample_label(transport), ha="center", fontsize=10)
    handles = _legend_handles(transport)
    fig.legend(handles=handles, frameon=False, ncol=len(handles), loc="lower center",
               bbox_to_anchor=(.5, .008), handlelength=1.65, columnspacing=.85,
               handletextpad=.42, borderaxespad=0, fontsize=9)
    fig.savefig(outfile, backend="pgf")
    plt.close(fig)


def slope_table(panels):
    def row(label, values):
        return label + " & " + " & ".join(values) + r" \\"
    return "\n".join((
        r"\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}ccccc@{}}\toprule",
        row("Dimension $d$", (f"${d}$" for d in panels)),
        r"\midrule",
        row("Fitted slope", (f"${p.slope:.3f}$" for p in panels.values())),
        row(r"95\% bootstrap interval", (f"$[{a:.3f}, {b:.3f}]$" for a, b in
                                            (p.slope_limits for p in panels.values()))),
        row("Reference exponent", (f"${p.reference:.3f}$" for p in panels.values())),
        r"\bottomrule\end{tabular*}",
    ))


TITLES = {
    "rkhs": r"RKHS tangent projection on $\mathbb{R}^d$",
    "torus_rkhs": r"RKHS tangent projection on $\mathbb{T}^d$",
    "euclidean": r"Wasserstein parallel transport on $\mathbb{R}^d$",
    "torus": r"Wasserstein parallel transport on $\mathbb{T}^d$",
}
DESIGN = {
    "rkhs": r"""The input field on a uniform ellipsoid is the sum of a known gradient and a
    divergence-free rotation tangent to the boundary. The gradient is the exact projection.
    The loss integrates the squared vector error under the source law and takes its square root.""",
    "torus_rkhs": r"""Under the uniform source law $\nu$, the observed field is $v=g+0.8Jg$,
    where $g_j(x)=\sqrt{2/d}\cos(2\pi x_j)$ and $J$ rotates each coordinate pair by $90^\circ$.
    The field $g$ is a periodic gradient and $Jg$ is divergence-free, so the exact projection is $g$.""",
    "euclidean": r"""A linear optimal map deforms one uniform ellipsoid into another.
    The exact parallel field is available in closed form, and the tangent projection is active
    along the path. Error is measured under the target law $\mu_1$.""",
    "torus": r"""A smooth periodic map deforms the uniform source on the flat torus.
    The parallel field is known in closed form, has a nonzero component in each coordinate,
    and requires tangent projection along the path. Error is measured under the uniform source law $\nu$.""",
}
TRANSPORT_TUNING = r"""For $s=18$, the step count is
$N=\max\{2,\operatorname{round}(1.5\,n^{s/(5s+2d)})\}$.
Each step uses $m=\lfloor n/N\rfloor$ incoming paths and ridge $0.1\,m^{-2s/(2s+d)}$."""
DETAILS = {
    "rkhs": r"""The Mat\'ern potential kernel has Sobolev order $19$ and length scale $0.5$.
    With $s=18$, the ridge is $\lambda_n=0.1\,n^{-2s/(2s+d)}$.
    The dashed line shows the theoretical exponent $-s/(2s+d)$ for the unsquared $L^2$ error.
    Its height is anchored at the first median.""",
    "torus_rkhs": r"""The estimator fits all $n$ sampled vectors with the same periodic
    Mat\'ern gradient kernel as torus transport (Sobolev order $19$, length scale $0.5$).
    It uses $s=18$ and $\lambda_n=0.1\,n^{-2s/(2s+d)}$. The dashed line gives the projection
    bound exponent $-s/(2s+d)$, anchored at the first median. The $L^2(\nu)$ error uses
    4,096 scrambled Sobol points drawn independently of the training sample. Pages 5--6 extend
    the $d=16$ experiment to 50,000 observations.""",
    "euclidean": r"""Exact quadratic transport matches $n$ source observations to $n$ target
    observations one to one. The estimator transfers one velocity along each path and fits
    a Mat\'ern RKHS gradient at each step. """ + TRANSPORT_TUNING,
    "torus": r"""The empirical coupling uses squared shortest-path distances on the torus
    between two samples of size $n$. Each step uses a block of matched paths
    and a periodic Mat\'ern RKHS gradient fit. """ + TRANSPORT_TUNING,
}
WPT_GUIDE = r"""The dashed line uses $-s/(5s+2d)$, anchored at the first median.
The manuscript proves this exponent for a wavelet plug-in map on the torus with independent
projection blocks. Here the empirical coupling and the projection fits share data.
The gray curve isolates error from the finite number of steps using population maps and projections."""


def build(output=TARGET):
    panels = read_panels()
    # Use the same error scale for both projection pages, including all
    # intervals, fits, and reference curves. The WPT pages share their own scale.
    values_to_plot = []
    for key in ("rkhs", "torus_rkhs"):
        for panel in panels[key].values():
            values_to_plot.extend((panel.lower, panel.upper, np.exp(panel.intercept)*panel.n**panel.slope,
                                   panel.median[0]*(panel.n/panel.n[0])**panel.reference))
    projection_ylim = (np.min(values_to_plot)/1.16, np.max(values_to_plot)*1.16)
    bookmarks = {"rkhs": "RKHS tangent projection on Euclidean space",
                 "torus_rkhs": "RKHS tangent projection on the flat torus",
                 "euclidean": "WPT on Euclidean space", "torus": "WPT on the flat torus"}
    with TemporaryDirectory() as temp_dir:
        tmp = Path(temp_dir)
        pages = []
        for i, (kind, values) in enumerate(panels.items()):
            with mpl.rc_context({**sweep_plot.STYLE, "pgf.preamble": r"\pagestyle{empty}"}):
                limits = (.007, .98) if kind in ("euclidean", "torus") else projection_ylim
                plot_grid(kind, values, tmp / (kind + ".pdf"), limits)
            if i:
                pages.append(r"\newpage")
            pages.extend((
                r"\pdfbookmark[0]{" + bookmarks[kind] + "}{" + kind + "}",
                r"\noindent{\LARGE " + TITLES[kind] + r"}\par\vspace{5pt}",
                r"\begin{minipage}[t][3.35\baselineskip][t]{\linewidth}" + DESIGN[kind] + r"\end{minipage}",
                r"\par\vspace{6pt}\includegraphics[width=\linewidth]{" + kind + r".pdf}\par\vspace{8pt}",
                r"{\large Estimated log--log slopes}\par\vspace{4pt}",
                r"{\small " + slope_table(values) + r"}\par\vspace{5pt}",
                r"""Each marker is the median of 24 independent trials. Slopes fit the seven log medians
                against $\log n$. Pointwise intervals for the medians and intervals for the slopes use
                4,000 bootstrap resamples within each sample size.""",
                r"\par\vspace{8pt}" + DETAILS[kind],
            ))
            if kind in ("euclidean", "torus"):
                pages.append(r"\par\vspace{5pt}" + WPT_GUIDE)
        with mpl.rc_context({**sweep_plot.STYLE, "pgf.preamble": r"\pagestyle{empty}"}):
            pages.extend(appendix_pages(tmp))
        compile_report(tmp, pages, output, 6)


def compile_report(tmp, pages, output, page_count):
    preamble = r"""\documentclass[10pt,letterpaper]{article}
\usepackage[hmargin=.68in,top=.87in,bottom=.55in,headheight=14pt,headsep=19pt]{geometry}
\usepackage{graphicx,amsmath,amssymb,booktabs,fancyhdr,xcolor}
\usepackage[hidelinks,pdfauthor={},pdftitle={Convergence of Wasserstein estimators},
pdfsubject={RKHS tangent projection and empirical parallel transport on Euclidean space and the flat torus}]{hyperref}
\definecolor{ink}{HTML}{2C3830}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\color{ink}\small Convergence of Wasserstein estimators}
\fancyhead[R]{\color{ink}\small\thepage\ of 6}
\renewcommand{\headrulewidth}{.35pt}
\setlength{\parindent}{0pt}\renewcommand{\arraystretch}{1.25}
\begin{document}
"""
    tex = tmp / "convergence.tex"
    preamble = preamble.replace(r"\thepage\ of 6",r"\thepage\ of " + str(page_count))
    tex.write_text(preamble + "\n\n".join(pages) + "\n" + r"\end{document}")
    for _ in range(2):
        log = subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode", tex.name],
                             cwd=tmp, capture_output=True, text=True)
        if log.returncode:
            raise RuntimeError(log.stdout[-4000:])
    if "Overfull" in log.stdout:
        raise ValueError("LaTeX layout exceeded a margin:\n" +
                         "\n".join(line for line in log.stdout.splitlines() if "Overfull" in line))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tmp / "convergence.pdf", output)


if __name__ == "__main__":
    build()
