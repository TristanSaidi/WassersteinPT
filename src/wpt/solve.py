"""Full mixed-Hessian kernel solves on the six-size sweep."""
import ctypes as ct
from functools import lru_cache
from itertools import combinations, product
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import ive, roots_genlaguerre, gamma
from numpy.ctypeslib import ndpointer

from .sweep_kernel import radial_terms, gradient_matrix

F64 = ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
F32 = ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
BINS = 8192


def backend(path):
    try:
        lib = ct.CDLL(str(path))
    except OSError as exc:
        raise OSError(f"{exc}. Build the WPT libraries with 'make -C src/wpt'.") from exc
    lib.apply.argtypes = [ct.c_int]*5 + [F64]*5
    lib.apply.restype = None
    if hasattr(lib, "multiply"):
        lib.packed_size.argtypes = [ct.c_int]
        lib.packed_size.restype = ct.c_size_t
        lib.build.argtypes = [ct.c_int]*4 + [F64, F64, F32, ct.c_void_p]
        lib.multiply.argtypes = [ct.c_int]*4 + [F32, F32, ct.c_void_p, F32, F64]
        lib.build.restype = lib.multiply.restype = None
    return lib


@lru_cache(maxsize=10)
def radial_table(d, periodic):
    bound = d/np.pi**2 if periodic else 4.
    q = np.linspace(0,bound,BINS+1)
    a,b = radial_terms(np.sqrt(q)[:,None],np.zeros((1,1)),19-d//2,.5)
    ab = np.column_stack((a.ravel(), b.ravel()/((2*np.pi)**2 if periodic else 1)))
    table = np.empty((BINS,2,4))
    for offset,start,stop in ((0,0,1),(-1,1,BINS-1),(-2,BINS-1,BINS)):
        nodes = np.arange(4)+offset
        poly = np.linalg.inv(np.vander(nodes,4,increasing=True))
        values = ab[np.arange(start,stop)[:,None]+nodes]
        table[start:stop] = np.einsum("kj,bjl->blk",poly,values)
    return table


def encode(x, periodic):
    if periodic:
        return np.ascontiguousarray(np.hstack((np.sin(2*np.pi*x),np.cos(2*np.pi*x))))
    return np.ascontiguousarray(x)


def columns(x):
    n,d = x.shape
    out = np.zeros((d, ((n+15)//16)*16+144),dtype=np.float32)
    out[:,:n] = x.T
    return out


@lru_cache(maxsize=20)
def modes(d, degree):
    p = 19-d//2
    if d<=4:
        freq = [m for m in product(range(-degree,degree+1),repeat=d)
                if 0<sum(abs(v) for v in m)<=degree and next(v for v in m if v)>0]
    else:
        eye = np.eye(d,dtype=int)
        freq = list(eye)+list(2*eye)
        if degree>=3:
            freq.extend(list(3*eye))
            for i,j,k in combinations(range(d),3):
                for sign,other in product((-1,1),repeat=2):
                    freq.append(eye[i]+sign*eye[j]+other*eye[k])
        for j,k in combinations(range(d),2):
            freq.extend((eye[j]+eye[k],eye[j]-eye[k]))
            if degree>=3:
                for sign in (-1,1):
                    freq.extend((2*eye[j]+sign*eye[k],eye[j]+sign*2*eye[k]))
    t,w = roots_genlaguerre(64,p-1)
    bessel = ive(np.arange(degree+1)[:,None],p/(np.pi**2*t))
    weights = w/gamma(p)*bessel[0]**d
    freq = np.asarray(freq)
    eta = []
    for m in freq:
        coeff = weights @ np.prod((bessel/bessel[0])[abs(m[m!=0])],axis=0)
        eta.append(4*np.pi**2*np.dot(m,m)*coeff)
    return freq,np.array(eta)


def periodic_inverse(x,shift):
    n,d = x.shape
    degree = {2:6,4:5 if n>=16000 else 4 if n>=2000 else 3,
              8:3 if n>=4000 else 2,12:3 if n>=16000 else 2}.get(d,2)
    dtype = np.float32 if d==12 and degree==3 else np.float64
    freq,eta = modes(d,degree)
    p = 19-d//2
    delta = shift+4*p/(p-1)-2*eta.sum()/d
    dim = 2*len(eta)
    core = delta*np.eye(dim)
    blocks = []
    for j in range(d):
        subset = np.flatnonzero(freq[:,j])
        local = freq[subset]
        phases = (2*np.pi*x)@local.T
        weight = np.sqrt(2*eta[subset])*local[:,j]/np.linalg.norm(local,axis=1)
        features = np.hstack((np.cos(phases)*weight,np.sin(phases)*weight))
        cols = np.r_[subset,subset+len(eta)]
        core[np.ix_(cols,cols)] += features.T@features
        blocks.append((cols,features.astype(dtype,copy=False)))
    factor = cho_factor(core,check_finite=False)
    def apply(v):
        v = v.reshape(n,d)
        small = v.astype(dtype,copy=False)
        rhs = np.zeros(dim)
        for j,(cols,features) in enumerate(blocks):
            rhs[cols] += features.T@small[:,j]
        solved = cho_solve(factor,rhs,check_finite=False).astype(dtype)
        out = v.copy()
        for j,(cols,features) in enumerate(blocks):
            out[:,j] -= features@solved[cols]
        return out.ravel()
    return apply


def euclidean_inverse(x,shift,rank):
    n,d = x.shape
    p = 19-d//2
    count = min(n,rank//d)
    centers = x[np.linspace(0,n-1,count,dtype=int)]
    width = count*d
    cross = np.empty((n*d,width),dtype=float)
    core = shift*gradient_matrix(centers,centers,p,.5)
    for first in range(0,n,1024):
        part = gradient_matrix(x[first:first+1024],centers,p,.5)
        cross[first*d:first*d+len(part)] = part
        core += part.T@part
    core.flat[::width+1] += np.max(np.diag(core))*1.e-11
    factor = cho_factor(core,check_finite=False)
    def apply(v):
        rhs = cross.T@v
        sol = cho_solve(factor,rhs,check_finite=False)
        return v-cross@sol
    return apply


class Field:
    def __init__(self,x,coeff,periodic,lib,threads):
        self.x = encode(x,periodic)
        self.coeff = coeff
        self.periodic = periodic
        self.lib = lib
        self.threads = threads
        self.table = radial_table(x.shape[1],periodic)

    def __call__(self,q):
        q = np.ascontiguousarray(q, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != self.coeff.shape[1] or not np.isfinite(q).all():
            raise ValueError("Expected finite query points in the fitted dimension")
        if not self.periodic and np.any(np.sum(q**2, axis=1) > 1 + 1e-12):
            raise ValueError("The Euclidean query points must lie in the unit ball")
        out = np.empty(q.shape)
        self.lib.apply(*q.shape,self.periodic,self.threads,len(self.x),encode(q,self.periodic),
                       self.x,self.table,self.coeff,out)
        return out


def solve(x,y,ridge,periodic,lib,threads=4,verbose=False,rank=256,tol=3e-6):
    start = time.monotonic()
    n,d = x.shape
    shift = n*ridge
    inv = periodic_inverse(x,shift) if periodic else (hermite_inverse(x,shift,-rank) if rank<0 else euclidean_inverse(x,shift,rank))
    setup = time.monotonic()-start
    points = encode(x,periodic)
    table = radial_table(d,periodic)

    def accurate(v):
        output = np.empty(n*d)
        lib.apply(n,d,periodic,threads,n,points,points,table,v,output)
        return output + shift*v

    # The packed single-precision iteration requires AVX-512. Elsewhere
    # use the same double-precision operator as the residual calculation.
    multiply = accurate
    if hasattr(lib, "multiply"):
        coords = columns(points)
        size = lib.packed_size(n)
        a = np.empty(size, dtype='f')
        # The final vector can read up to 15 elements past the last ratio.
        b = np.empty(size, dtype='f') if n<=32768 else np.empty(size+15, dtype=np.uint16)
        lib.build(n,d,periodic,threads,points,table,a,b.ctypes.data)

        def multiply(v):
            output = np.empty(n*d)
            lib.multiply(n,d,periodic,threads,coords,a,b.ctypes.data,columns(v.reshape(n,d)),output)
            return output + shift*v

    if verbose:
        print('setup',n,d,periodic,round(setup,2),round(time.monotonic()-start,2),flush=True)
    op = LinearOperator((n*d,n*d),matvec=multiply,dtype=float)
    pre = LinearOperator(op.shape,matvec=inv,dtype=float)
    coeff = np.zeros(n*d)
    r = y.ravel()
    ynorm = np.linalg.norm(r)
    steps = 0
    def count(_):
        nonlocal steps
        steps+=1
        if verbose and steps%25==0:
            print('iterations',steps,'time',round(time.monotonic()-start,2),flush=True)
    relative = 1.
    for iteration in range(6):
        inner = min(.25,max(3e-5,.7*tol/relative))
        update,status = cg(op,r,M=pre,rtol=inner,atol=0,maxiter=600,callback=count)
        if status:
            raise ArithmeticError(('CG',n,d,status))
        coeff += update
        r = y.ravel() - accurate(coeff)
        relative = np.linalg.norm(r)/ynorm
        if verbose:
            print('residual',steps,relative,'time',round(time.monotonic()-start,2),flush=True)
        if relative < tol:
            break
    else:
        raise ArithmeticError(('residual',n,d,relative))
    return Field(x,coeff.reshape(n,d),periodic,lib,threads),relative,steps


@lru_cache(maxsize=20)
def monomials(d,degree):
    from itertools import combinations_with_replacement
    terms = [term for k in range(degree+1) for term in combinations_with_replacement(range(d), k)]
    indices = {m:i for i,m in enumerate(terms)}
    powers = np.array([np.bincount(m,minlength=d) for m in terms],dtype=int)
    derivative = []
    for j in range(d):
        nonzero = np.flatnonzero(powers[:,j])
        parents = []
        for index in nonzero:
            m = list(terms[index])
            m.remove(j)
            parents.append(indices[tuple(m)])
        derivative.append((nonzero,np.array(parents),powers[nonzero,j]))
    return terms, indices, powers, derivative


def hermite_inverse(x,shift,degree):
    # Use an exponential-series approximation only as a preconditioner.
    # Each scalar feature exp(-a||x||^2/2) x^m sqrt(a^|m|/m!) contributes
    # one sparse polynomial derivative and a common radial derivative.
    n,d = x.shape
    terms,indices,powers,derivative = monomials(d,degree)
    width = len(terms)
    a = 4.
    r2 = np.sum(x*x,axis=1)
    features = np.empty((n,width),order='F')
    features[:,0] = np.exp(-.5*a*r2)
    for index,term in enumerate(terms[1:],1):
        j = term[-1]
        features[:,index] = features[:,indices[term[:-1]]]*x[:,j]*np.sqrt(a/powers[index,j])
    order = powers.sum(axis=1)
    # Euler's homogeneous function identity gives the radial cross terms.
    core = features.T @ ((a*a*r2)[:,None]*features)
    core -= a*(order[None,:]+order[:,None])*(features.T@features)
    parent_count = len(terms)-int(np.sum(order==degree))
    lower = features[:,:parent_count]
    gram = lower.T @ lower
    operations = []
    for idx,parents,power in derivative:
        factors = np.sqrt(a*power)
        core[np.ix_(idx,idx)] += gram[np.ix_(parents,parents)]*np.outer(factors,factors)
        operations.append((idx,parents,factors))
    # Approximate the isotropic diagonal contribution from omitted degrees.
    p = 19-d//2
    delta = shift+max(0.,4*p/(p-1)-np.trace(core)/(n*d))
    core.flat[::width+1] += delta
    factor = cho_factor(core,check_finite=False)
    def apply(v):
        v = v.reshape(n,d)
        rhs = features.T@(-a*np.sum(x*v,axis=1))
        grad = lower.T@v
        for j,(idx,parents,scale) in enumerate(operations):
            rhs[idx] += scale*grad[parents,j]
        coeff = cho_solve(factor,rhs,check_finite=False)
        linears = np.zeros((parent_count,d))
        for j,(idx,parents,scale) in enumerate(operations):
            linears[parents,j] = scale*coeff[idx]
        return (v-lower@linears+(a*(features@coeff))[:,None]*x).ravel()
    return apply
