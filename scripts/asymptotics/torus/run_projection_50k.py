"""Large d=16 torus projection with the original full kernel and checked residuals.

Build the numerical backend as described in projection_diagnosis/50k_methods.md.
The Fourier features precondition CG; every training site enters each kernel product.
"""
import argparse
import csv
import ctypes as ct
from itertools import combinations
from math import gamma as gamma_scalar
from pathlib import Path
import time

import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import ive, roots_genlaguerre, gamma
from threadpoolctl import threadpool_limits

from geometry import l2_error, unit_samples
from run_projection_sweep import projection_input, score_rule, SEED
import sweep_periodic_kernel as kernel

D=16
P=11
BINS=8192


def backend(path):
    lib=ct.CDLL(str(path.resolve()))
    f64=ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    if hasattr(lib, "product"):
        f32=ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
        lib.packed_size.argtypes=[ct.c_int]
        lib.packed_size.restype=ct.c_size_t
        lib.prepare.argtypes=[ct.c_int,ct.c_int,f64,f64,f64,f32,f32]
        lib.product.argtypes=[ct.c_int,ct.c_int,f32,f32,f32,f32,f32,f64]
        lib.prepare.restype = lib.product.restype = None
    lib.accurate.argtypes=[ct.c_int,ct.c_int,f64,f64,f64,f64,f64]
    lib.accurate.restype = None
    return lib


def radial_table():
    # Uniform in squared chord distance. Each row holds the cubic interpolants
    # at four adjacent samples in local coordinates [0,1].
    q=np.linspace(0,D/np.pi**2,BINS+1)
    a,b=kernel.radial_terms(np.sqrt(q)[:,None],np.zeros((1,1)),P,.5)
    ab=np.column_stack((a.ravel(),b.ravel()/(2*np.pi)**2))
    table=np.empty((BINS,2,4))
    for offset,start,stop in ((0,0,1),(-1,1,BINS-1),(-2,BINS-1,BINS)):
        nodes=np.arange(4)+offset
        poly=np.linalg.inv(np.vander(nodes,4,increasing=True))
        values=ab[np.arange(start,stop)[:,None]+nodes]
        table[start:stop]=np.einsum("kj,bjl->blk",poly,values)
    return table


def precondition(x,shift):
    n,d=x.shape
    eye=np.eye(d,dtype=int)
    frequencies=list(eye)+list(2*eye)
    for j,k in combinations(range(d),2):
        frequencies.extend((eye[j]+eye[k],eye[j]-eye[k]))
    modes=np.array(frequencies)
    t,w=roots_genlaguerre(64,P-1)
    beta=P/(np.pi**2*t)
    bessel=ive(np.arange(3)[:,None],beta)
    weights=w/gamma(P)*bessel[0]**d
    factors={}
    eta=[]
    for m in modes:
        shape=tuple(sorted(abs(m[m!=0])))
        if shape not in factors:
            coeff=weights@np.prod((bessel/bessel[0])[list(shape)],axis=0)
            factors[shape]=4*np.pi**2*sum(v*v for v in shape)*coeff
        eta.append(factors[shape])
    eta=np.array(eta)
    dim=2*len(eta)
    # The average omitted diagonal is used only to scale the preconditioner.
    delta=shift+4*P/(P-1)-2*eta.sum()/d
    core=delta*np.eye(dim)
    blocks=[]
    for j in range(d):
        subset=np.flatnonzero(modes[:,j])
        local=modes[subset]
        phases=(2*np.pi*x)@local.T
        weight=np.sqrt(2*eta[subset])*local[:,j]/np.linalg.norm(local,axis=1)
        features=np.hstack((np.cos(phases)*weight,np.sin(phases)*weight))
        cols=np.r_[subset,subset+len(eta)]
        core[np.ix_(cols,cols)]+=features.T@features
        blocks.append((cols,features))
    factor=cho_factor(core,check_finite=False)
    def apply(v):
        v=v.reshape(n,d)
        rhs=np.zeros(dim)
        for j,(cols,features) in enumerate(blocks):
            rhs[cols]+=features.T@v[:,j]
        solved=cho_solve(factor,rhs,check_finite=False)
        out=v.copy()
        for j,(cols,features) in enumerate(blocks):
            out[:,j]-=features@solved[cols]
        return out.ravel()
    return LinearOperator((n*d,n*d),matvec=apply,dtype=float)


def trial(n,rep,threads,lib,verbose):
    tic=time.monotonic()
    x=unit_samples(np.random.default_rng(np.random.SeedSequence([SEED,D,n,rep])),n,D)
    ridge=.1*n**(-36/52)
    y=projection_input(x).ravel()
    s=np.sin(2*np.pi*x); c=np.cos(2*np.pi*x)
    table=radial_table()
    pre=precondition(x,n*ridge)
    def accurate(v):
        out=np.empty_like(y)
        lib.accurate(n,threads,s,c,table,v,out)
        return out+n*ridge*v
    product=accurate
    if hasattr(lib, "product"):
        sf=s.astype('f')
        cf=c.astype('f')
        a,b=(np.empty(lib.packed_size(n),dtype='f') for _ in range(2))
        lib.prepare(n,threads,s,c,table,a,b)
        def product(v):
            out=np.empty_like(y)
            lib.product(n,threads,sf,cf,a,b,v.astype('f'),out)
            return out+n*ridge*v
    op=LinearOperator((len(y),len(y)),matvec=product,dtype=float)
    coeff=np.zeros_like(y)
    r=y.copy()
    ynorm=np.linalg.norm(y)
    steps=0
    def count(_):
        nonlocal steps
        steps+=1
        if verbose and steps%20==0: print(n,rep,'iterations',steps,'seconds',round(time.monotonic()-tic),flush=True)
    for iteration in range(5):
        # Recenter each solve on a fully recomputed double-precision residual.
        tol=max(5e-6,min(.15,5e-9/(np.linalg.norm(r)/ynorm)))
        correction,status=cg(op,r,M=pre,rtol=tol,atol=0,maxiter=500,callback=count)
        if status: raise ArithmeticError(('CG',n,rep,status))
        coeff+=correction
        r=y-accurate(coeff)
        relative=np.linalg.norm(r)/ynorm
        if verbose: print(n,rep,'refinement',iteration+1,'residual',relative,flush=True)
        if relative<1.8e-8: break
    else: raise ArithmeticError(('residual',relative))
    # Cubic interpolation on four consecutive nodes has absolute remainder
    # <= h**4 max|f''''|/24. The Matérn gamma mixture bounds that derivative
    # on the entire squared-distance interval, including coincident centers.
    h=(D/np.pi**2)/BINS
    a_error=h**4/24*2*22**5*gamma_scalar(P-5)/gamma_scalar(P)
    b_error=h**4/24*4*22**6*gamma_scalar(P-6)/gamma_scalar(P)/(2*np.pi)**2
    interpolation_allowance=n*(a_error+D*b_error)*np.linalg.norm(coeff)/ynorm
    if relative+interpolation_allowance>=2e-8:
        raise ArithmeticError(('full-kernel residual bound',relative,interpolation_allowance))
    model=kernel._GradientField(kernel._embed(x),coeff.reshape(n,D),P,relative)
    rows=np.random.default_rng(25638).choice(n,64,replace=False)
    direct=model(x[rows])+n*ridge*coeff.reshape(n,D)[rows]-y.reshape(n,D)[rows]
    direct_residual=np.linalg.norm(direct)/np.linalg.norm(y.reshape(n,D)[rows])
    if direct_residual>4e-8: raise ArithmeticError(('direct Bessel check',direct_residual))
    q,truth=score_rule(D)
    return dict(d=D,n=n,replicate=rep,ridge=ridge,rkhs_l2_error=l2_error(model(q),truth),
                relative_residual=relative,iterations=steps,seconds=time.monotonic()-tic,
                interpolation_allowance=interpolation_allowance,direct_row_residual=direct_residual)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',type=Path,required=True)
    parser.add_argument('--sizes',type=int,nargs='+',required=True)
    parser.add_argument('--replicates',type=int,nargs='+',required=True)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--verbose',action='store_true')
    args=parser.parse_args()
    if args.threads < 1 or min(args.sizes) < 64 or min(args.replicates) < 0:
        parser.error("Use positive threads, at least 64 samples, and nonnegative replicate IDs.")
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.replicates)) != len(args.replicates):
        parser.error("Each size and replicate ID must appear once.")
    lib=backend(args.backend)
    done=set()
    if args.output.exists() and args.output.stat().st_size:
        with args.output.open(newline="") as f:
            reader = csv.DictReader(f)
            expected = ["d", "n", "replicate", "ridge", "rkhs_l2_error", "relative_residual",
                        "iterations", "seconds", "interpolation_allowance", "direct_row_residual"]
            if reader.fieldnames != expected:
                raise ValueError(f"Incompatible checkpoint header in {args.output}")
            for row in reader:
                n, rep = int(row["n"]), int(row["replicate"])
                error = float(row["rkhs_l2_error"])
                residual = float(row["relative_residual"]) + float(row["interpolation_allowance"])
                if (int(row["d"]) != D or n < 64 or rep < 0 or (n, rep) in done or
                        float(row["ridge"]) != .1*n**(-36/52) or not (0 < residual < 2e-8) or
                        not (np.isfinite(error) and error > 0)):
                    raise ValueError(f"Incompatible checkpoint entry at size {n}, replicate {rep}")
                done.add((n, rep))
    with threadpool_limits(limits=args.threads),args.output.open('a',newline='') as f:
        for rep in args.replicates:
            for n in args.sizes:
                if (n,rep) in done: continue
                row=trial(n,rep,args.threads,lib,args.verbose)
                wr=csv.DictWriter(f,fieldnames=row)
                if f.tell()==0: wr.writeheader()
                wr.writerow(row)
                f.flush()
                print(row,flush=True)
