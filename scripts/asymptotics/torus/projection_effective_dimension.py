"""Population effective dimensions for the periodic Matérn projection kernel."""
from collections import Counter
from itertools import chain
from math import factorial, prod
from pathlib import Path
import csv

import numpy as np
from scipy.special import gamma, ive, roots_genlaguerre


def partitions(total, limit, slots):
    if total==0:
        yield ()
        return
    if slots==0: return
    for first in range(min(total,limit),0,-1):
        for rest in partitions(total-first,first,slots-1):
            yield (first,)+rest


def spectrum(d, cutoff, nodes):
    p=19-d//2
    x,w=roots_genlaguerre(nodes,p-1)
    beta=p/(4*np.pi**2*.5**2*x)
    bessel=ive(np.arange(cutoff+1)[:,None],beta)
    # Dividing by the zero-order Bessel factor allows padded zero frequencies.
    weights=w/gamma(p)*bessel[0]**d
    ratios=bessel/bessel[0]
    eigenvalues=[]
    multiplicities=[]
    for shape in chain.from_iterable(partitions(j,j,d) for j in range(1,cutoff+1)):
        k=len(shape)
        ways=factorial(d)//(factorial(d-k)*prod(factorial(c) for c in Counter(shape).values()))
        coeff=weights@np.prod(ratios[list(shape)],axis=0)
        eigenvalues.append(4*np.pi**2*sum(v*v for v in shape)*coeff)
        multiplicities.append(2**k*ways)
    return np.array(eigenvalues),np.array(multiplicities,dtype=float)


def calculate(d,cutoff=24):
    eig,mult=spectrum(d,cutoff,96)
    check,check_mult=spectrum(d,cutoff,144)
    np.testing.assert_array_equal(mult,check_mult)
    # Bound changes under quadrature refinement in total eigenvalue mass.
    quadrature_change=mult@abs(check-eig)
    p=19-d//2
    trace=4*d*p/(p-1)
    missing=trace-mult@check
    if missing< -1e-9: raise ValueError('trace exceeded')
    rows=[]
    for n in (64,128,256,512,1024,2048,4096,8192,16384,25000,32768,50000,65536,2**20,2**32):
        ridge=.1*n**(-36/(36+d))
        response=check/(check+ridge)
        D=mult@response
        D2=mult@(response**2)
        previous_ridge=.1*(n/2)**(-36/(36+d))
        previous_D2=mult@((check/(check+previous_ridge))**2)
        local_rms_slope=.5*np.log2(D2/previous_D2)-.5
        uncertainty=(max(0,missing)+quadrature_change)/ridge
        # D2 has the same conservative missing-tail bound as D1.
        rank_lower=D/(n*d)-(D2+uncertainty)/D
        first=check[0]/(check[0]+ridge)
        # For h equal to the unit complex first Fourier mode, the random
        # variable Z=||E_n h||^2 is a weighted sum of empirical Fourier powers.
        mean=first*(D/d-first)/n
        var_upper=2*(n-1)/n**3 * first**2 * ((D2+uncertainty)/d-first**2)
        event_upper=var_upper/(var_upper+(mean-.25)**2) if mean>.25 else 1.
        rows.append(dict(d=d,n=n,ridge=ridge,dimension=D,dimension2=D2,
                         tail_and_quadrature=uncertainty,trace_omitted=missing,
                         quadrature_trace_difference=quadrature_change,proof_ratio=D**2/n,
                         sample_rayleigh_lower=rank_lower,stochastic_scale=np.sqrt(D/n),
                         first_harmonic_response=first,witness_mean_squared=mean,
                         witness_variance_upper=var_upper,proof_event_probability_upper=event_upper,
                         population_inverse_rotation_doubling_slope=local_rms_slope,
                         population_inverse_rotation_rms=np.sqrt(.64*D2/(d*n))))
    return rows


if __name__=="__main__":
    dest=Path(__file__).parent/"projection_diagnosis"/"population_dimensions.csv"
    rows=[row for d in (2,8,12,16) for row in calculate(d)]
    with dest.open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    for r in rows:
        if r['d']==16 and r['n'] in (64,512,4096,8192,16384,65536):
            print({k:round(r[k],5) for k in ('n','dimension','dimension2','tail_and_quadrature','proof_ratio','sample_rayleigh_lower','stochastic_scale','population_inverse_rotation_rms')})
