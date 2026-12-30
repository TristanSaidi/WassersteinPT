"""Positive quadrature lower bounds plus a trace remainder for d=16."""
from collections import Counter
from math import factorial,prod
from pathlib import Path
import csv
import numpy as np
from scipy.special import ive, gammainc, gammaincc
from projection_effective_dimension import partitions

def enclosure(cutoff=15, bins=8192):
    d,p,length=16,11,.5
    edges=np.geomspace(.5,60.,bins+1)
    t0,t1=edges[:-1],edges[1:]
    mass=np.where(t0<p, gammainc(p,t1)-gammainc(p,t0),
                   gammaincc(p,t0)-gammaincc(p,t1))
    low,high=p/(4*np.pi**2*length**2*t1),p/(4*np.pi**2*length**2*t0)
    # I_m(b) increases with b. Use I_m(low) and exp(-d*high) on each bin.
    scaled=ive(np.arange(cutoff+1)[:,None],low)
    ratios=scaled/scaled[0]
    weights=mass*np.exp(-d*(high-low))*scaled[0]**d
    modes=[]; multiplicities=[]
    for total in range(1,cutoff+1):
        for k in partitions(total,total,d):
            m=len(k)
            ways=2**m*factorial(d)//(factorial(d-m)*prod(factorial(c) for c in Counter(k).values()))
            coeff=weights@np.prod(ratios[list(k)],axis=0)
            modes.append(4*np.pi**2*sum(j*j for j in k)*coeff*(1-1e-10))
            multiplicities.append(ways)
    modes=np.array(modes); multiplicities=np.array(multiplicities,dtype=float)
    residual=4*d*p/(p-1)-multiplicities@modes
    assert residual>0
    percent_rows=[]
    for n in (64,128,256,512,1024,2048,4096,8192,16384,25000,32768,50000,65536):
        ridge=.1*n**(-36/52); w=modes/(modes+ridge)
        D=multiplicities@w; D2=multiplicities@(w*w); err=residual/ridge
        # The leading response is between w[0] and one.
        mean_low=w[0]*(D/d-1)/n
        var_upper=2*(n-1)/n**3*(D2+err)/d
        prob=var_upper/(var_upper+(mean_low-.25)**2) if mean_low>.25 else 1.
        percent_rows.append(dict(n=n,trace_remainder=residual,D_lower=D,D_upper=D+err,
                                 D2_lower=D2,D2_upper=D2+err,
                                 uniform_design_norm_lower=D/(n*d)-(D2+err)/D,
                                 witness_mean_squared_lower=mean_low,proof_event_probability_upper=prob))
    return percent_rows


if __name__=="__main__":
    rows=enclosure()
    path=Path(__file__).parent/'projection_diagnosis'/'proof_event_enclosures.csv'
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    for r in rows:
        if r['n'] in (4096,8192,16384): print(r)
