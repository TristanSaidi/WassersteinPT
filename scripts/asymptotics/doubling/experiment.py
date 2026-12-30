"""Replay archived trials or extend the convergence study across five dimensions."""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parents[1]))
sys.path.insert(0, str(ROOT))
import sweep_geometry as euclidean
from torus import geometry as periodic
from src.wpt import solve, transport

DIMS = transport.DIMS
SIZES = (2048, 4096, 8192, 16384, 32768, 65536)


def design(domain, d, n, rep):
    seed = 202612081 if domain == 'torus' else 20261208
    rng = np.random.default_rng(np.random.SeedSequence([seed, d, n, rep]))
    if domain == 'torus':
        source = periodic.unit_samples(rng, n, d)
        target = periodic.map_points(periodic.unit_samples(rng, n//2, d))
    else:
        start, end = euclidean.axes(d)
        source = euclidean.unit_ball_samples(rng, n, d)*start
        target = euclidean.unit_ball_samples(rng, n//2, d)*end
    return source, target, rng


def cached_plan(domain, d, n, rep, x, y, backend, cache, threads):
    path = cache / f'{domain}_{d}_{n}_{rep}.npz'
    if path.is_file():
        with np.load(path) as data:
            return data['pairs'],float(data['gap'])
    cache.mkdir(parents=True, exist_ok=True)
    pairs, gap = transport._coupling(x, y, domain=='torus', backend, threads)
    tmp = path.with_suffix('.pending.npz')
    np.savez(tmp, pairs=pairs, gap=gap)
    tmp.replace(path)
    return pairs, gap


def run_one(kind,domain,d,n,rep,lib,auction,cache,threads,verbose=False):
    x,y,rng = design(domain,d,n,rep)
    torus = domain=='torus'
    geometry = periodic if torus else euclidean
    gap = None
    steps = 1
    m = n
    population = None
    if kind=='rkhs':
        ridge = transport._ridge(n, d)
        inputs = geometry.projection_input(x)
        model, residual, iterations = transport._project(x, inputs, ridge, torus, lib, threads, 5e-6, verbose)
        if torus:
            test = periodic.evaluation_points(12,d)
            truth = periodic.wpt_initial(test)
        else:
            test = euclidean.evaluation_ball(11,d)*euclidean.axes(d)[0]
            truth = euclidean.projection_truth(test)
    else:
        pairs,gap = cached_plan(domain,d,n,rep,x,y,auction,cache,threads)
        steps = transport._steps(n, d)
        m = 2 * (len(y) // steps)
        ridge = transport._ridge(m, d)
        model, residual, iterations = transport._transport(
            x, y, geometry.wpt_initial, torus, steps, rng, pairs, lib, threads, verbose)
        test = (periodic.evaluation_points(12,d) if torus
                else euclidean.evaluation_ball(11,d)*euclidean.axes(d)[1])
        truth = geometry.wpt_truth(test)
        population = geometry.population_error(d,steps)
    error = periodic.l2_error(model(test),truth)
    if not (np.isfinite(error) and error>0):
        raise ArithmeticError((domain,kind,d,n,rep,error))
    return dict(kind=kind,domain=domain,d=d,n=n,replicate=rep,error=error,
                population=population,steps=steps,paths=m,ridge=ridge,
                max_residual=residual,iterations=iterations,dual_gap=gap)


def archived():
    def rows(path):
        with path.open(newline='') as stream:
            yield from csv.DictReader(stream)
    files = [
        ('euclidean',ROOT/'trials_dimensions.csv',['rkhs','wpt']),
        ('torus',ROOT/'torus/dimension_sweep/torus_trials.csv',['wpt']),
        ('torus',ROOT/'torus/dimension_sweep/projection_trials.csv',['rkhs']),
        ('torus',ROOT/'torus/projection_diagnosis/large_sample_trials.csv',['rkhs']),
        ('torus',ROOT/'torus/projection_diagnosis/through_50k_trials.csv',['rkhs'])]
    for domain,path,kinds in files:
        for row in rows(path):
            d,n,r = (int(row[key]) for key in ('d','n','replicate'))
            if n not in SIZES or r>=8:
                continue
            for kind in kinds:
                val = row[kind+'_l2_error'] if kind+'_l2_error' in row else row['l2_error']
                steps = int(row['steps']) if kind=='wpt' else 1
                m = 2*(n//2//steps)
                pop = row['population_l2_error'] if kind=='wpt' else None
                yield dict(kind=kind,domain=domain,d=d,n=n,replicate=r,error=val,population=pop,
                           steps=steps,paths=m,ridge=.1*m**(-36/(36+d)),
                           max_residual=row.get('relative_residual'),iterations=row.get('iterations'),dual_gap=None)


def key(row):
    return row['kind'],row['domain'],int(row['d']),int(row['n']),int(row['replicate'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kernel',type=Path,default=transport.HERE/'kernel.so')
    parser.add_argument('--auction',type=Path,default=transport.HERE/'assignment.so')
    parser.add_argument('--cache',type=Path,default=ROOT/'output/plans')
    parser.add_argument('--sizes',nargs='+',type=int,default=SIZES)
    parser.add_argument('--dims',nargs='+',type=int,default=DIMS)
    parser.add_argument('--kinds',nargs='+',default=['rkhs','wpt'])
    parser.add_argument('--domains',nargs='+',default=['euclidean','torus'])
    parser.add_argument('--reps',nargs='+',type=int,default=range(8))
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--verbose',action='store_true')
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / 'output' / ('replay.csv' if args.replay else 'fits.csv')
    if not (set(args.dims)<=set(DIMS) and set(args.sizes)<=set(SIZES)
            and set(args.kinds)<={'rkhs','wpt'} and set(args.domains)<={'euclidean','torus'}
            and set(args.reps)<=set(range(8)) and args.threads>0):
        parser.error('Invalid sweep parameters')
    lib = solve.backend(args.kernel.resolve())
    saved = {key(r):r for r in archived()}
    done = set() if args.replay else set(saved)
    if args.output.exists():
        with args.output.open(newline='') as f:
            for row in csv.DictReader(f):
                if key(row) in done or not 0<float(row['error'])<10 or not 0<=float(row['max_residual'])<1e-5:
                    raise ValueError(f'Invalid checkpoint entry {key(row)}')
                done.add(key(row))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('a',newline='') as f:
        for rep in args.reps:
            for n in args.sizes:
                for d in args.dims:
                    for domain in args.domains:
                        for kind in args.kinds:
                            job = (kind,domain,d,n,rep)
                            if job in done or (args.replay and job not in saved):
                                continue
                            start = time.monotonic()
                            print('start',job,flush=True)
                            row = run_one(*job,lib,args.auction.resolve(),args.cache,args.threads,args.verbose)
                            row['seconds'] = time.monotonic()-start
                            if args.replay:
                                row['change'] = float(row['error'])-float(saved[job]['error'])
                            writer = csv.DictWriter(f,fieldnames=row)
                            if not f.tell():
                                writer.writeheader()
                            writer.writerow(row)
                            f.flush()
                            done.add(job)
                            print('saved',job,row['error'],row['iterations'],round(row['seconds'],2),flush=True)


if __name__=='__main__':
    main()
