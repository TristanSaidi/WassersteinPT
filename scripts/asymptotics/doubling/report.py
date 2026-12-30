"""Build the log-log convergence panels and their slope summaries."""
import argparse
import csv
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import matplotlib as mpl

if __package__:
    from .experiment import HERE, DIMS, SIZES, archived, key
else:
    from experiment import HERE, DIMS, SIZES, archived, key
import convergence_report as report
from sweep_plot import STYLE, save_records

REPLICATES = 4
PAGES = {
    'rkhs': ('rkhs','euclidean'),
    'torus_rkhs': ('rkhs','torus'),
    'euclidean': ('wpt','euclidean'),
    'torus': ('wpt','torus'),
}
BOOKMARKS = [
    'RKHS tangent projection on Euclidean space',
    'RKHS tangent projection on the flat torus',
    'WPT on Euclidean space', 'WPT on the flat torus',
]
N = np.asarray(SIZES)
OUTPUT = HERE/'wasserstein_2048_to_65536.pdf'


def collect(fits=HERE/'fits.csv'):
    data = {key(row):dict(row,origin='archived',seconds=None) for row in archived() if int(row['replicate']) < REPLICATES}
    with fits.open(newline='') as f:
        for row in csv.DictReader(f):
            k = key(row)
            if k[-1] >= REPLICATES:
                continue
            if k in data:
                raise ValueError(f'Duplicate trial {k}')
            data[k] = dict(row,origin='new')
    required = set(product(['rkhs','wpt'],['euclidean','torus'],DIMS,SIZES,range(REPLICATES)))
    if set(data)!=required:
        raise ValueError(f'Missing {len(required-set(data))} trials, {len(set(data)-required)} extra')
    for (kind,domain,d,n,_),row in data.items():
        steps = 1 if kind=='rkhs' else round(1.5*n**(18/(90+2*d)))
        if kind == 'wpt' and int(row.get('target_n') or 0) != n:
            raise ValueError(f'Expected {n} targets for {key(row)}')
        paths = n // steps
        assert (int(row['steps']),int(row['paths']))==(steps,paths)
        assert np.isclose(float(row['ridge']),.1*paths**(-36/(36+d)),rtol=1e-13,atol=0)
        assert 0<float(row['error'])<10
        if row['origin']=='new':
            assert 0<=float(row['max_residual']) < (5e-6 if kind=='rkhs' else 1e-5)
            if kind=='wpt':
                assert 0<=float(row['dual_gap'])<3e-12
    return data


def quantile(array):
    return np.quantile(array,[.025,.975],axis=-1)


def summarize(data):
    panels,summary,points = {},{},[]
    for page,(kind,domain) in PAGES.items():
        panels[page] = {}
        summary[page] = {}
        for d in DIMS:
            trials = [[data[kind,domain,d,n,r] for r in range(REPLICATES)] for n in SIZES]
            errors = np.array([[float(row['error']) for row in sample] for sample in trials])
            population = None
            if kind=='wpt':
                population = np.array([np.unique([float(row['population']) for row in sample]).item()
                                       for sample in trials])
            rng = np.random.default_rng([4528,d,int(kind=='wpt'),int(domain=='torus')])
            med = np.median(errors,axis=1)
            boot = np.array([np.median(rng.choice(x,(4000,len(x))),axis=1) for x in errors])
            low,high = quantile(boot)
            ref = -18/(36+d) if kind=='rkhs' else -18/(90+2*d)
            stats = dict(kind=kind,domain=domain,d=d,reference=ref)
            for label,k in [('full',6),('early',3),('late',3),('last',2)]:
                subset = slice(0,k) if label=='early' else slice(-k,None)
                log_n = np.log(N[subset])
                slope,base = np.polyfit(log_n,np.log(med[subset]),1)
                draws = np.polyfit(log_n,np.log(boot[subset]),1)[0]
                stats[label] = slope
                stats[label+'_low'],stats[label+'_high'] = quantile(draws)
                if label=='full':
                    panels[page][d] = report.Panel(N,med,low,high,slope,base,ref,
                                                   tuple(quantile(draws)),population)
            summary[page][d] = stats
            for j,n in enumerate(SIZES):
                points.append(dict(kind=kind,domain=domain,d=d,n=n,replicates=REPLICATES,median=med[j],
                                   low=low[j],high=high[j],reference=med[0]*(n/N[0])**ref,
                                   population=None if population is None else population[j]))
    return panels,summary,points


def slope_table(stats):
    def line(label,values):
        return label+' & '+' & '.join(values)+r' \\'
    rows = [r'\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}ccccc@{}}\toprule',
            line('Dimension $d$', [f'${d}$' for d in DIMS]), r'\midrule']
    for label,part in [('2,048--65,536','full'),('2,048--8,192','early'),('16,384--65,536','late'),('32,768--65,536','last')]:
        rows.append(line(label,[f"${row[part]:.3f}$" for row in stats.values()]))
        rows.append(line(r'95\% interval',[f"$[{row[part+'_low']:.3f}, {row[part+'_high']:.3f}]$"
                                            for row in stats.values()]))
    rows += [r'\midrule',line('Reference exponent',[f"${row['reference']:.3f}$" for row in stats.values()]),
             r'\bottomrule\end{tabular*}']
    return '\n'.join(rows)


def limits(panels,names):
    series = []
    for page in names:
        for panel in panels[page].values():
            series.extend([panel.lower,panel.upper,np.exp(panel.intercept)*N**panel.slope,
                           panel.median[0]*(N/N[0])**panel.reference])
            if panel.population is not None:
                series.append(panel.population)
    return np.min(series)/1.14,np.max(series)*1.14


def build_manuscript(panels, output_dir):
    """Write one two-domain figure per estimator for the Simulation Study."""
    style = {**STYLE, 'pgf.preamble': r'\usepackage{amssymb}\pagestyle{empty}',
             'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'axes.titlesize': 11.5}
    with mpl.rc_context(style):
        for kind, pages in (('rkhs', ('rkhs', 'torus_rkhs')), ('wpt', ('euclidean', 'torus'))):
            report.plot_domains(panels, pages, output_dir / f'loglog_{kind}.pdf',
                                limits(panels, pages), sizes=SIZES)


def build(panels,stats,output=OUTPUT,projection_only=False):
    proj_range = limits(panels,['rkhs','torus_rkhs'])
    wpt_range = limits(panels,['euclidean','torus'])
    pages = []
    with TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for i,(page,(kind,domain)) in enumerate(PAGES.items()):
            if projection_only and kind != 'rkhs':
                continue
            interval = proj_range if kind=='rkhs' else wpt_range
            with mpl.rc_context({**STYLE,'pgf.preamble':r'\pagestyle{empty}'}):
                report.plot_grid(page,panels[page],tmp/(page+'.pdf'),interval,sizes=SIZES)
            if i:
                pages.append(r'\newpage')
            pages.extend([
                r'\pdfbookmark[0]{'+BOOKMARKS[i]+'}{'+page+'}',
                r'{\LARGE '+report.TITLES[page]+r'}\par\vspace{5pt}',
                r'\begin{minipage}[t][3.3\baselineskip][t]{\linewidth}'+report.DESIGN[page]+r'\end{minipage}',
                r'\par\vspace{5pt}\includegraphics[width=\linewidth]{'+page+r'.pdf}\par\vspace{7pt}',
                r'{\large Log--log slopes by sample range}\par\vspace{3pt}',
                r'{\small\renewcommand{\arraystretch}{1.04}'+slope_table(stats[page])+r'}\par\vspace{7pt}',
                r'''Each point is the median of four trials. The dotted line fits all six log medians against $\log n$.
                The 95\% intervals use 4,000 within-size bootstrap resamples. With four trials, they give a rough indication of variability.''',
            ])
            if kind=='rkhs':
                count = '4,096' if domain=='torus' else '2,048'
                pages.append(r'''\par\vspace{6pt}The Mat\'ern potential kernel has Sobolev order 19 and length scale $0.5$.
                    With $s=18$, the ridge is $0.1n^{-2s/(2s+d)}$. The dashed line uses the theoretical
                    exponent $-s/(2s+d)$ for the unsquared error, anchored at the 2,048-sample median.
                    Each fit uses all $n$ centers. The shared integration rule uses '''+count+
                             r' scrambled Sobol points independent of the training samples.')
            else:
                metric = 'Euclidean' if domain=='euclidean' else 'torus'
                pages.append(r"\par\vspace{5pt}The quadratic "+metric+r""" coupling matches $n$ source observations to $n$ targets one to one.
                    At each step we transfer one velocity per path and fit a Mat\'ern RKHS gradient.
                    With $s=18$, we use $N=\max(2,\mathrm{round}(1.5n^{s/(5s+2d)}))$ steps, each with
                    $m=\lfloor n/N\rfloor$ paths and ridge $0.1m^{-2s/(2s+d)}$.
                    \par\vspace{4pt}The dashed reference $-s/(5s+2d)$ comes from the torus theorem for a wavelet
                    map with independent projection blocks. Our empirical coupling and projections share data.
                    Gray shows the error of $N$ population steps.""")
        report.compile_report(tmp,pages,output,2 if projection_only else 4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--manuscript', action='store_true',
                      help='Render two compact 2-by-5 figures for the manuscript.')
    mode.add_argument('--projection-only', action='store_true',
                      help='Render the two RKHS pages from the saved sweep.')
    parser.add_argument('--fits', type=Path, default=HERE/'fits.csv',
                        help='Checkpoint to combine with the archived trials.')
    parser.add_argument('--output-dir', type=Path, default=HERE.parent/'output')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trials = collect(args.fits)
    panels, stats, points = summarize(trials)
    if args.manuscript:
        build_manuscript(panels, args.output_dir)
        raise SystemExit(0)
    filename = 'rkhs_tangent_projection_2048_to_65536.pdf' if args.projection_only else OUTPUT.name
    build(panels, stats, args.output_dir / filename, args.projection_only)
    if not args.projection_only:
        save_records(args.output_dir / 'trials.csv', [trials[k] for k in sorted(trials)])
        save_records(args.output_dir / 'slopes.csv', [row for page in stats.values() for row in page.values()])
        save_records(args.output_dir / 'medians.csv', points)
