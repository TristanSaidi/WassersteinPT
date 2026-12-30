"""Extend the original torus projection experiment using a blocked exact kernel solve."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits
from geometry import unit_samples, l2_error
from run_projection_sweep import projection_input, score_rule, SEED, S
import sweep_periodic_kernel as kernel

OUT = Path(__file__).parent / "projection_diagnosis"


def fit(x, y, ridge, block=384):
    n,d = x.shape
    points=kernel._embed(x)
    p=19-d//2
    a,b=(np.empty((n,n)) for _ in range(2))
    for i in range(0,n,block):
        row=slice(i,i+block)
        a[row],b[row]=kernel.radial_terms(points.embedded[row],points.embedded,p,0.5)
    def apply(z):
        z=z.reshape(n,d)
        lifted=np.hstack((z*points.frame[:,:d],z*points.frame[:,d:]))
        out=np.empty_like(z)
        for i in range(0,n,block):
            row=slice(i,i+block)
            # Embedded positions are perpendicular to the local tangent frame.
            # Both self-position terms in the radial Hessian therefore vanish.
            weighted=points.embedded[row]@lifted.T
            weighted*=b[row]
            ambient=a[row]@lifted+weighted@points.embedded
            out[row]=ambient[:,:d]*points.frame[row,:d]+ambient[:,d:]*points.frame[row,d:]
        return (out+n*ridge*z).ravel()
    op=LinearOperator((n*d,n*d),matvec=apply,dtype=float)
    steps=0
    def count(_):
        nonlocal steps
        steps+=1
    rhs=y.ravel()
    coeff,status=cg(op,rhs,M=kernel._preconditioner(points,p,n*ridge),rtol=1e-8,atol=0,maxiter=1500,callback=count)
    relative=np.linalg.norm(apply(coeff)-rhs)/np.linalg.norm(rhs)
    if status or not (relative<2e-8):
        raise ArithmeticError((status,relative))
    return kernel._GradientField(points,coeff.reshape(n,d),p,relative),steps


def trial(n,rep):
    d=16
    start=time.monotonic()
    rng=np.random.default_rng(np.random.SeedSequence([SEED,d,n,rep]))
    x=unit_samples(rng,n,d)
    ridge=.1*n**(-2*S/(2*S+d))
    model,steps=fit(x,projection_input(x),ridge)
    q,truth=score_rule(d)
    return dict(d=d,n=n,replicate=rep,ridge=ridge,rkhs_l2_error=l2_error(model(q),truth),
                relative_residual=model.relative_residual,iterations=steps,seconds=time.monotonic()-start)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes',nargs='+',type=int,required=True)
    parser.add_argument('--replicates',nargs='+',type=int,required=True)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    done=set()
    if args.output.exists():
        with args.output.open() as f:
            done={(int(r['n']),int(r['replicate'])) for r in csv.DictReader(f)}
    with threadpool_limits(limits=args.threads), args.output.open('a',newline='') as f:
        for rep in args.replicates:
            for n in args.sizes:
                if (n,rep) in done: continue
                row=trial(n,rep)
                writer=csv.DictWriter(f,fieldnames=row)
                if f.tell()==0: writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(row,flush=True)
