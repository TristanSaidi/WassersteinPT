import numpy as np
import scipy.linalg as linalg
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .wpt import gaussian


def step_gauss_pt(A_t, a_t, B, M_t, sigma_0, stepsize):
    """Advance one Euler step of Gaussian parallel transport for Brenier maps.

    Parameters
    ----------
    A_t : np.ndarray
        Current symmetric matrix component of the tangent vector.
    a_t : np.ndarray
        Current vector component of the tangent (kept constant here).
    B : np.ndarray
        Brenier matrix of the geodesic at t=1.
    M_t : np.ndarray
        Matrix M_t for the geodesic at time t.
    sigma_0 : np.ndarray
        Base covariance at t=0.
    stepsize : float
        Euler step size for advancing A_t.

    Returns
    -------
    A_t_new : np.ndarray
        Updated symmetric matrix component.
    a_t_new : np.ndarray
        Updated vector component (unchanged in this model).
    """
    M_inv = np.linalg.inv(M_t)
    Q_t = M_inv.T @ np.linalg.inv(sigma_0) @ M_inv
    S_t = (np.eye(len(a_t)) - B) @ M_inv
    dot_A = gaussian.tangent_derivative(A_t, Q_t, S_t)
    # update A_t using Euler's method
    A_t_new = A_t + dot_A * stepsize
    assert np.allclose(A_t_new, A_t_new.T), "A_t is not symmetric"
    a_t_new = a_t # a_t remains constant in this case
    return A_t_new, a_t_new

class Tangent:
    def __init__(self ):
        """Base Tangent class.

        Parameters
        ----------
        A : np.ndarray
            Matrix component of the tangent vector.
        a : np.ndarray
            Vector component of the tangent vector.
        """
        pass

    def pushforward_measure(self, t):
        """Compute the pushforward mean and covariance at time t."""
        pass

    def interpolate(self):
        pass

    def parallel_transport(self):
        pass



class EmpiricalMeasure:
    def __init__(self, locs, weights):
        """Empirical measure class.

        Parameters
        ----------
        locs : np.ndarray
            Locations of the empirical measure.
        weights : np.ndarray
            Weights of the empirical measure.
        """
        self.locs = locs
        self.weights = weights / weights.sum()


def interp_tan(tangent, t_0, t_1):
    # get the interpolated map along the geodesic described by tangent at time t_0 and t_1
    assert 0 <= t_0 <= 1 and 0 <= t_1 <= 1, "t_0 and t_1 should be in [0, 1]."
    if tangent.vels is not None and tangent.src_measure.locs is not None:
        return interp_tan_vel(tangent, t_0, t_1)
    elif tangent.coupling is not None and tangent.src_measure.locs is not None and tangent.locs_dst is not None:
        return interp_tan_coupling(tangent, t_0, t_1)

def interp_tan_vel(tangent: "W2EuclideanTangent", t_0, t_1):
    # tangent is vel-mode and represents the full geodesic from src to dst
    X0 = np.asarray(tangent.src_measure.locs)
    w0 = np.asarray(tangent.src_measure.weights)
    V  = np.asarray(tangent.vels)

    if V.shape != X0.shape:
        raise ValueError("tangent.vels must have same shape as src_measure.locs")

    # positions at time t0
    X_t0 = X0 + t_0 * V

    # incremental displacement from t0 to t1
    V_inc = (t_1 - t_0) * V

    src_t0 = EmpiricalMeasure(locs=X_t0, weights=w0.copy())
    return W2EuclideanTangent(src_measure=src_t0, vels=V_inc)



def interp_tan_coupling(tangent, t_0, t_1, eps=0.0):
    """
    Induce a coupling-tangent from time t_0 to t_1 along the displacement interpolation
    defined by (coupling, locs_src, locs_dst).

    Returns
    -------
    W2EuclideanTangent in coupling-mode:
        locs_src := support of mu_{t0}
        locs_dst := support of mu_{t1}
        coupling := a coupling matrix whose row/col sums equal the weights of mu_{t0}, mu_{t1}.
    """
    assert tangent.coupling is not None
    assert tangent.src_measure.locs is not None and tangent.locs_dst is not None
    assert 0.0 <= t_0 <= 1.0 and 0.0 <= t_1 <= 1.0

    P = tangent.coupling  # may be sparse or dense
    X = np.asarray(tangent.src_measure.locs)
    Y = np.asarray(tangent.locs_dst)

    n, m = P.shape
    if X.shape[0] != n:
        raise ValueError(f"locs_src has {X.shape[0]} points but coupling has {n} rows")
    if Y.shape[0] != m:
        raise ValueError(f"locs_dst has {Y.shape[0]} points but coupling has {m} cols")

    # Extract nonzero entries — works for both sparse and dense
    if sp.issparse(P):
        P_coo = P.tocoo()
        if eps > 0:
            mask = P_coo.data > eps
            ii = P_coo.row[mask].astype(int)
            jj = P_coo.col[mask].astype(int)
            masses = P_coo.data[mask]
        else:
            ii = P_coo.row.astype(int)
            jj = P_coo.col.astype(int)
            masses = P_coo.data.copy()
    else:
        P = np.asarray(P)
        if eps > 0:
            ii, jj = np.nonzero(P > eps)
        else:
            ii, jj = np.nonzero(P)
        masses = P[ii, jj]

    if ii.size == 0:
        # no mass - return empty
        d = X.shape[1]
        return W2EuclideanTangent(
            src_measure=EmpiricalMeasure(np.zeros((0, d)), np.zeros(0)),
            locs_dst=np.zeros((0, d)),
            coupling=sp.csr_matrix((0, 0)),
        )

    masses = np.asarray(masses, dtype=float)    # (K,)
    Xi = X[ii]                                  # (K,d)
    Yj = Y[jj]                                  # (K,d)

    # Expanded supports at t0 and t1
    Z0 = (1.0 - t_0) * Xi + t_0 * Yj            # (K,d)
    Z1 = (1.0 - t_1) * Xi + t_1 * Yj            # (K,d)

    # Compress duplicates separately on each side
    # NOTE: exact float equality is assumed here. If you expect roundoff noise, see note below.
    uniq0, inv0 = np.unique(Z0, axis=0, return_inverse=True)  # inv0 in {0..N0-1}
    uniq1, inv1 = np.unique(Z1, axis=0, return_inverse=True)  # inv1 in {0..N1-1}

    N0 = uniq0.shape[0]
    N1 = uniq1.shape[0]

    # Build the compressed coupling as sparse COO then CSR
    coup01 = sp.coo_matrix((masses, (inv0, inv1)), shape=(N0, N1)).tocsr()

    new_weights_0 = np.asarray(coup01.sum(axis=1)).ravel()  # (N0,)
    new_src_measure = EmpiricalMeasure(locs=uniq0, weights=new_weights_0)

    return W2EuclideanTangent(src_measure=new_src_measure, locs_dst=uniq1, coupling=coup01)

def cost_euclidean(src, dst):
    import ot

    # compute the cost matrix between src and dst in the Euclidean space
    # ot.dist uses BLAS and avoids materialising the (n, m, d) broadcast tensor
    return ot.dist(src, dst, metric='euclidean')

# general case
def quadratic_coupling(src, dst, cost):
    import ot

    # compute the optimal transport map from src to dst with cost function cost
    cost_sq = cost ** 2
    gamma, status = ot.emd(src, dst, M=cost_sq, numItermax=10_000_000, log=True)
    if status["result_code"] != 1 or status.get("warning"):
        raise RuntimeError(f"Quadratic OT failed: {status['warning']}")
    if (not np.isfinite(gamma).all() or gamma.min() < 0
            or np.max(np.abs(gamma.sum(axis=1) - src)) > 1e-9
            or np.max(np.abs(gamma.sum(axis=0) - dst)) > 1e-9):
        raise ArithmeticError("Invalid quadratic OT plan or marginals")
    # Convert to sparse immediately to avoid holding the full (n x m) dense
    # matrix downstream — the OT plan is typically supported on a map so
    # the sparse representation is O(n) rather than O(n*m).
    gamma_sparse = sp.csr_matrix(gamma)
    del gamma
    return gamma_sparse

def coupling_to_tan(coupling, src: EmpiricalMeasure, locs_dst):
    # if coupling supported on a map, return vector field. Otherwise, return coupling
    locs_src = src.locs
    # A coupling is supported on a map if each source location sends mass to at most one target
    if sp.issparse(coupling):
        cx = coupling.tocsr()
        row_nnz = np.diff(cx.indptr)
        if np.all(row_nnz <= 1):
            # For rows with no mass (row_nnz == 0), cx.indices won't have an entry;
            # find destination index per row safely via argmax on each row.
            dst_idx = np.array(cx.argmax(axis=1)).ravel()
            vels = locs_dst[dst_idx] - locs_src
            return W2EuclideanTangent(src_measure=src, vels=vels)
        return W2EuclideanTangent(src_measure=src, locs_dst=locs_dst, coupling=cx)
    else:
        row_nnz = np.count_nonzero(coupling, axis=1)
        if np.all(row_nnz <= 1):
            dst_idx = np.argmax(coupling, axis=1)
            vels = locs_dst[dst_idx] - locs_src
            return W2EuclideanTangent(src_measure=src, vels=vels)
        return W2EuclideanTangent(src_measure=src, locs_dst=locs_dst, coupling=coupling)

def wasserstein_logmap(src: EmpiricalMeasure, dst: EmpiricalMeasure):
    # compute the logarithmic map of dst at src in the Wasserstein space (for empirical measures)
    src_weights = src.weights
    dst_weights = dst.weights
    locs_src = src.locs
    locs_dst = dst.locs
    # compute the optimal transport map from src to dst
    cost = cost_euclidean(locs_src, locs_dst)
    coupling = quadratic_coupling(src_weights, dst_weights, cost)
    # compute the tangent vector from src to dst
    tangent = coupling_to_tan(coupling, src, locs_dst)
    return tangent

# tangents will be vector fields supported on the source
def expmap_euclidean(src, tangent):
    # compute the exponential map of tangent at src
    return src + tangent

def logmap_euclidean(src, dst):
    # compute the logarithmic map of dst at src
    return dst - src

def wasserstein_expmap_coupling(base: EmpiricalMeasure, tangent: Tangent = None):
    # compute the exponential map of tangent at src in the Wasserstein space (for empirical measures)
    locs_dst = tangent.locs_dst
    coupling = tangent.coupling
    dst_weights = np.asarray(coupling.sum(axis=0)).ravel()
    assert dst_weights.shape[0] == locs_dst.shape[0], "The number of destination locations must match the number of columns in the coupling matrix."
    return EmpiricalMeasure(locs_dst, dst_weights)

def align_by_nearest(X_from, X_to, tol=1e-7):
    """
    For each row in X_to, find nearest row in X_from.
    Returns indices into X_from. Raises if max dist > tol.
    """
    tree = cKDTree(np.asarray(X_from))
    dists, idx = tree.query(np.asarray(X_to), k=1)

    maxd = float(np.max(dists)) if dists.size else 0.0
    if maxd > tol:
        bad = int(np.argmax(dists))
        raise ValueError(
            f"Support alignment failed: max NN dist {maxd:.3e} exceeds tol={tol}. "
            f"Bad index={bad}."
        )
    return idx

def transport_field_under_coupling(vels_src, coupling):
    """
    vels_src : (n_src, d)
    coupling : (n_src, n_dst) with nonnegative entries — dense or sparse

    Returns
    -------
    vels_dst : (n_dst, d), where vels_dst[j] = sum_i coupling[i,j] vels_src[i] / sum_i coupling[i,j]
    dst_weights : (n_dst,), column sums of coupling
    """
    V = np.asarray(vels_src)
    if V.ndim != 2:
        raise ValueError("vels_src must be 2D (n_src, d)")

    if sp.issparse(coupling):
        Gamma = coupling.tocsr()
        if Gamma.shape[0] != V.shape[0]:
            raise ValueError("coupling rows must match vels_src length")
        dst_weights = np.asarray(Gamma.sum(axis=0)).ravel()  # (n_dst,)
        # sparse matmul: (n_dst, n_src) @ (n_src, d) — only touches nonzeros
        num = np.asarray(Gamma.T @ V)
    else:
        Gamma = np.asarray(coupling)
        if Gamma.ndim != 2:
            raise ValueError("coupling must be 2D")
        if Gamma.shape[0] != V.shape[0]:
            raise ValueError("coupling rows must match vels_src length")
        dst_weights = Gamma.sum(axis=0)
        num = Gamma.T @ V

    vels_dst = np.zeros((coupling.shape[1], V.shape[1]), dtype=V.dtype)
    mask = dst_weights > 0
    vels_dst[mask] = num[mask] / dst_weights[mask, None]
    return vels_dst, dst_weights

class W2EuclideanTangent(Tangent):
    def __init__(self, src_measure: EmpiricalMeasure, vels = None, coupling = None, locs_dst = None):
        """Tangent vector in the P_2(R^d) space.

        Parameters
        ----------
        vels : np.ndarray
            Velocities of the tangent vectors.
        locs : np.ndarray
            Locations of the tangent vectors.
        """
        super().__init__()
        # either (vels, locs_src), or (coupling, locs_src, locs_dst)
        if vels is not None and src_measure is not None:
            assert coupling is None and locs_dst is None, "If vels and locs_src are provided, coupling and locs_dst should be None."
        elif coupling is not None and src_measure is not None and locs_dst is not None:
            assert vels is None, "If coupling, locs_src and locs_dst are provided, vels should be None."
        else:
            raise ValueError("Either (vels, locs_src) or (coupling, locs_src, locs_dst) should be provided.")
        self.vels = vels
        self.src_measure = src_measure
        self.coupling = coupling
        self.locs_dst = locs_dst

    def pushforward_measure(self, t):
        """Compute the pushforward mean and covariance at time t."""
        # Compute the pushforward mean and covariance at time t
        

    def interpolate(self):
        pass


    def wasserstein_expmap(self):
        # compute the exponential map of tangent at src in the Wasserstein space (for empirical measures)
        # for now, we only implement the case where tangent is given by velocities at the support of src
        if self.vels is not None and self.src_measure.locs is not None:
            return wasserstein_expmap_vel(self.src_measure, self)
        elif self.coupling is not None and self.src_measure.locs is not None and self.locs_dst is not None:
            return wasserstein_expmap_coupling(self.src_measure, self)
        else:
            raise ValueError("Tangent must be given by either (vels, locs_src) or (coupling, locs_src, locs_dst).")

    def parallel_transport(self, src: EmpiricalMeasure, dst: EmpiricalMeasure,
                           n=1, project=False, tol=1e-8, project_args=None):
        """Advect velocities, optionally projecting after each step.

        True fits a Gaussian random-feature gradient. A callable receives
        the transported velocity tangent and returns its projection.
        """
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer")
        tangent = barycentric_projection_tangent(self) if self.coupling is not None else self
        geodesic_tangent = wasserstein_logmap(src, dst)
        projector = project if callable(project) else project_tan_rkhs
        options = dict(project_args or {})
        if project and not callable(project):
            if not options.pop("rkhs", True):
                raise ValueError("Only RKHS projection is supported. Use project=False to disable it.")
            if options.get("return_projector"):
                raise ValueError("Call project_tan_rkhs directly to return a fitted projector.")
            # Reuse the bandwidth and Fourier basis along the path.
            if options.get("sigma") is None:
                options["sigma"] = choose_sigma_knn(
                    tangent.src_measure.locs, options.get("k_bandwidth", 25),
                    options.get("min_sigma", 1e-8),
                )
            if "rff_seed" in options:
                options["seed"] = options.pop("rff_seed")
            if options.get("seed") is None:
                options["seed"] = np.random.SeedSequence()

        for step in range(n):
            increment = interp_tan(geodesic_tangent, step / n, (step + 1) / n)
            tangent = parallel_transport_incremental(tangent, increment, tol=tol)
            if project:
                tangent = projector(tangent, **options)
        return tangent


def choose_sigma_knn(X, k_bandwidth=25, min_sigma=1e-8):
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if n <= 1:
        return 1.0
    tree = cKDTree(X)
    kq = min(max(2, k_bandwidth + 1), n)
    dists, _ = tree.query(X, k=kq)
    k0 = min(k_bandwidth, n - 1)
    kth = dists[:, k0]
    kth = kth[np.isfinite(kth)]
    if kth.size == 0:
        raise ValueError("Failed to choose sigma.")
    return max(float(np.mean(kth)), float(min_sigma))


class GaussianGradientRFFProjector:
    """
    Approximate gradient-RKHS projector using random Fourier features for the
    scalar Gaussian kernel.

    f_beta(x) = beta^T phi(x),
    grad f_beta(x) = J_phi(x)^T beta.
    """

    def __init__(self, sigma=None, n_rff=1000, k_bandwidth=25,
                 min_sigma=1e-8, seed=None):
        self.sigma = sigma
        self.n_rff = int(n_rff)
        self.k_bandwidth = k_bandwidth
        self.min_sigma = min_sigma
        self.seed = seed

        self.Omega = None   # (D, d)
        self.b = None       # (D,)
        self.beta = None    # (D,)
        self.d = None

    def _fit_features(self, X):
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        self.d = d

        sigma = self.sigma
        if sigma is None:
            sigma = choose_sigma_knn(
                X, k_bandwidth=self.k_bandwidth, min_sigma=self.min_sigma
            )
        self.sigma = float(sigma)

        rng = np.random.default_rng(self.seed)
        self.Omega = rng.standard_normal((self.n_rff, d)) / self.sigma
        self.b = rng.uniform(0.0, 2.0 * np.pi, size=self.n_rff)

    def feature_jacobian_terms(self, X):
        """
        Returns S with shape (n, D), where
            S[i,r] = sqrt(2/D) * sin(omega_r^T x_i + b_r)

        Then
            grad phi_r(x_i) = -S[i,r] * omega_r.
        """
        X = np.asarray(X, dtype=float)
        Z = X @ self.Omega.T + self.b[None, :]
        S = np.sqrt(2.0 / self.n_rff) * np.sin(Z)
        return S

    def fit(self, X, V, lam=1e-4, sample_weight=None, jitter=1e-10):
        X = np.asarray(X, dtype=float)
        V = np.asarray(V, dtype=float)
        n, d = X.shape
        if V.shape != X.shape:
            raise ValueError("X and V must have same shape.")

        self._fit_features(X)
        D = self.n_rff

        if sample_weight is None:
            w = np.ones(n, dtype=float) / n
        else:
            w = np.asarray(sample_weight, dtype=float).reshape(-1)
            if w.shape[0] != n:
                raise ValueError("sample_weight must have length n.")
            if np.any(w < 0) or w.sum() <= 0:
                raise ValueError("sample_weight must be nonnegative and not all zero.")
            w = w / w.sum()

        S = self.feature_jacobian_terms(X)      # (n, D)
        Omega = self.Omega                      # (D, d)

        # Sum the weighted Jacobian products without a dense matrix per point.
        weighted = w[:, None] * S
        M = (S.T @ weighted) * (Omega @ Omega.T)
        rhs = -np.sum(weighted * (V @ Omega.T), axis=0)
        M.flat[::D + 1] += lam + jitter

        try:
            self.beta = linalg.solve(M, rhs, assume_a='sym')
        except linalg.LinAlgError:
            self.beta = np.linalg.lstsq(M, rhs, rcond=None)[0]

        return self

    def grad(self, X):
        X = np.asarray(X, dtype=float)
        S = self.feature_jacobian_terms(X)      # (n, D)
        # grad f(x_i) = - (S[i] * beta)^T Omega
        return -(S * self.beta[None, :]) @ self.Omega


def project_tan_rkhs(
    tangent,
    sigma=None,
    lam=1e-4,
    n_rff=1000,
    sample_weight=None,
    jitter=1e-10,
    k_bandwidth=25,
    min_sigma=1e-8,
    seed=None,
    return_projector=False,
):
    """Project a weighted velocity field onto Gaussian random-feature gradients."""
    if tangent.coupling is not None:
        tangent_vel = barycentric_projection_tangent(tangent)
    else:
        tangent_vel = tangent

    X = np.asarray(tangent_vel.src_measure.locs, dtype=float)
    V = np.asarray(tangent_vel.vels, dtype=float)

    if sample_weight is None:
        sample_weight = np.asarray(tangent_vel.src_measure.weights, dtype=float)

    projector = GaussianGradientRFFProjector(
        sigma=sigma,
        n_rff=n_rff,
        k_bandwidth=k_bandwidth,
        min_sigma=min_sigma,
        seed=seed,
    )
    projector.fit(X, V, lam=lam, sample_weight=sample_weight, jitter=jitter)
    G = projector.grad(X)

    projected_tangent = W2EuclideanTangent(
        src_measure=tangent_vel.src_measure,
        vels=G,
    )

    if return_projector:
        return projected_tangent, projector
    return projected_tangent


# Retain the public notebook name for the sole empirical tangent projector.
project_tan = project_tan_rkhs


def deterministic_step_to_coupling(current: EmpiricalMeasure, incremental_tangent: W2EuclideanTangent):
    """
    Convert an incremental (locs_src, vels) step into a coupling (Gamma) using current.weights,
    compressing duplicate destinations.

    Returns
    -------
    locs_src : (n_src,d)  (should equal current.locs)
    locs_dst : (n_dst,d)  unique destination locations
    Gamma    : sparse (n_src,n_dst) deterministic coupling with row sums = current.weights
    next_measure : EmpiricalMeasure(locs_dst, dst_weights)
    """
    X = np.asarray(incremental_tangent.src_measure.locs)
    V = np.asarray(incremental_tangent.vels)
    if X.shape != current.locs.shape:
        raise ValueError("incremental_tangent.locs_src must match current.locs (same support ordering/size).")
    if V.shape != X.shape:
        raise ValueError("incremental_tangent.vels must have same shape as locs_src.")

    w = np.asarray(current.weights)
    if w.shape[0] != X.shape[0]:
        raise ValueError("current.weights length must match number of support points.")

    Y = X + V  # (n_src,d)

    # Merge duplicate Y locations
    uniqY, inv = np.unique(Y, axis=0, return_inverse=True)  # inv in {0..n_dst-1}
    n_src = X.shape[0]
    n_dst = uniqY.shape[0]

    # Build as sparse COO — deterministic map so exactly one nonzero per row
    Gamma = sp.csr_matrix((w, (np.arange(n_src), inv)), shape=(n_src, n_dst))

    dst_w = np.bincount(inv, weights=w, minlength=n_dst)
    next_measure = EmpiricalMeasure(uniqY, dst_w)
    return X, uniqY, Gamma, next_measure


def parallel_transport_incremental(tangent: W2EuclideanTangent,
                                  incremental_tangent: W2EuclideanTangent,
                                  tol=1e-8):
    if tangent.coupling is not None:
        raise ValueError("This routine transports velocity tangents only (tangent.coupling must be None).")
    if tangent.vels is None or tangent.src_measure.locs is None:
        raise ValueError("tangent must have (locs_src, vels).")

    current = tangent.src_measure
    # Case A: incremental step given as a coupling
    if incremental_tangent.coupling is not None:
        Gamma = incremental_tangent.coupling  # may be sparse — transport_field_under_coupling handles both
        X_step = np.asarray(incremental_tangent.src_measure.locs)
        Y_step = np.asarray(incremental_tangent.locs_dst)

        # Align tangent field from current support onto X_step
        # (handles permutation + floating drift + unique-compression differences)
        idx = align_by_nearest(current.locs, X_step, tol=tol)
        V_on_step = tangent.vels[idx]

        # Now apply the weighted conditional expectation under Gamma
        vels_dst, dst_w = transport_field_under_coupling(V_on_step, Gamma)

        next_measure = EmpiricalMeasure(Y_step, dst_w)
        new_tangent = W2EuclideanTangent(src_measure=next_measure, vels=vels_dst)
        return new_tangent

    # Case B: incremental step given as a velocity map -> construct implied coupling using current.weights
    elif incremental_tangent.vels is not None:
        # IMPORTANT: deterministic_step_to_coupling currently assumes exact locs_src match.
        # Make it tolerant too by aligning incremental locs_src to current.locs.
        X_inc = np.asarray(incremental_tangent.src_measure.locs)
        idx = align_by_nearest(current.locs, X_inc, tol=tol)

        # reorder current so it matches incremental ordering
        current_reindexed = EmpiricalMeasure(current.locs[idx], current.weights[idx])

        _, locs_dst_step, Gamma, next_measure = deterministic_step_to_coupling(current_reindexed, incremental_tangent)

        vels_dst, _ = transport_field_under_coupling(tangent.vels[idx], Gamma)
        new_tangent = W2EuclideanTangent(src_measure=next_measure, vels=vels_dst)
        return new_tangent

    else:
        raise ValueError("incremental_tangent must be either vel-mode or coupling-mode.")




def barycentric_projection_tangent(tan: W2EuclideanTangent, eps=1e-15):
    """
    Convert a coupling-mode W2EuclideanTangent into a velocity-mode tangent
    by barycentric projection (conditional expectation of Y given X).

    Parameters
    ----------
    tan : W2EuclideanTangent
        Must have coupling, locs_src, locs_dst.
    eps : float
        Small threshold to avoid division by zero for empty rows.

    Returns
    -------
    W2EuclideanTangent
        Velocity-mode tangent supported on tan.locs_src, with vels[i] = E[Y|X=x_i] - x_i.
    """
    if tan.coupling is None or tan.src_measure.locs is None or tan.locs_dst is None:
        raise ValueError("Input must be coupling-mode: need (coupling, locs_src, locs_dst).")

    if sp.issparse(tan.coupling):
        Gamma = tan.coupling.tocsr()
    else:
        Gamma = np.asarray(tan.coupling)        # (n,m)
    X = np.asarray(tan.src_measure.locs)            # (n,d)
    Y = np.asarray(tan.locs_dst)            # (m,d)

    if not sp.issparse(Gamma) and Gamma.ndim != 2:
        raise ValueError("coupling must be 2D")
    n, m = Gamma.shape
    if X.shape[0] != n:
        raise ValueError("coupling rows must match locs_src")
    if Y.shape[0] != m:
        raise ValueError("coupling cols must match locs_dst")
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("locs_src and locs_dst must be 2D arrays (n,d) and (m,d).")
    if X.shape[1] != Y.shape[1]:
        raise ValueError("locs_src and locs_dst must have the same ambient dimension.")

    row_mass = np.asarray(Gamma.sum(axis=1)).ravel()   # (n,)

    # Compute barycenters: (n,d) = (n,m) @ (m,d) / row_mass
    bary = np.asarray(Gamma @ Y)            # (n,d)
    vels = np.zeros_like(X, dtype=bary.dtype)

    mask = row_mass > eps
    vels[mask] = bary[mask] / row_mass[mask, None] - X[mask]

    # If some rows have ~0 mass, vels stays 0 there (safe fallback).
    return W2EuclideanTangent(src_measure=tan.src_measure, vels=vels)

def wasserstein_expmap_vel(base: EmpiricalMeasure, tangent: "W2EuclideanTangent", tol=1e-8):
    Xb = np.asarray(base.locs)
    wb = np.asarray(base.weights)

    Xt = np.asarray(tangent.src_measure.locs)
    Vt = np.asarray(tangent.vels)

    if Xt.shape != Vt.shape:
        raise ValueError("tangent.src_measure.locs and tangent.vels must have the same shape.")
    if Xb.shape[1] != Xt.shape[1]:
        raise ValueError("Ambient dimension mismatch.")
    if wb.shape[0] != Xb.shape[0]:
        raise ValueError("base.weights length must match base.locs.")

    # tolerant matching to pull the right weights (since Xt may be permuted / drifted)
    tree = cKDTree(Xb)
    dists, idx = tree.query(Xt, k=1)
    if np.max(dists) > tol:
        bad = int(np.argmax(dists))
        raise ValueError(
            f"Support of tangent not contained in base within tol={tol}. "
            f"Max dist={np.max(dists):.3e} at tangent index {bad}."
        )

    w_tan = wb[idx]

    new_locs = Xt + Vt
    unique_locs, inv = np.unique(new_locs, axis=0, return_inverse=True)
    combined_weights = np.bincount(inv, weights=w_tan, minlength=unique_locs.shape[0])

    return EmpiricalMeasure(unique_locs, combined_weights)



class BrenierGaussian(Tangent):
    def __init__(self, mean0, sigma0, A, a):
        """Brenier map for Gaussian measures along a geodesic.

        Parameters
        ----------
        mean0 : np.ndarray
            Base mean at t=0.
        sigma0 : np.ndarray
            Base covariance at t=0.
        A : np.ndarray
            Matrix component of the tangent vector.
        a : np.ndarray
            Vector component of the tangent vector.
        """
        self.mean0 = mean0
        self.sigma0 = sigma0
        self.a = a # tangent vector element 1
        self.A = A # tangent vector element 2
        self.brenier = np.eye(len(mean0)) + A # Brenier matrix =
        self.M_t = lambda t: np.eye(len(mean0)) + t * self.A # M_t = I + tA
        self.m_t = lambda t: self.mean0 + t * self.a # m_t = m_0 + ta

    def pushforward_measure(self, t):
        """Compute the pushforward mean and covariance at time t."""
        mean_t = self.m_t(t)
        sigma_t = self.M_t(t) @ self.sigma0 @ self.M_t(t).T
        return mean_t, sigma_t
    
    def interpolate(self, num_points):
        """Interpolate means and covariances along the geodesic.

        Parameters
        ----------
        num_points : int
            Number of interior points to sample (endpoints excluded).

        Returns
        -------
        interpolated_means : list[np.ndarray]
            Means along the path.
        interpolated_covariances : list[np.ndarray]
            Covariances along the path.
        """
        # exclude endpoints
        t_values = np.linspace(0, 1, num_points + 2)[1:-1]
        interpolated_means = []
        interpolated_covariances = []

        for t in t_values:
            mu_t, sigma_t = self.pushforward_measure(t)
            interpolated_means.append(mu_t)
            interpolated_covariances.append(sigma_t)

        return interpolated_means, interpolated_covariances
    
    def parallel_transport(self, geodesic_brenier, num_points, *, method="euler"):
        """Parallel transport the tangent vector along a geodesic.

        Parameters
        ----------
        geodesic_brenier : BrenierGaussian
            The geodesic defining the transport path.
        num_points : int
            Number of steps or output times, excluding time zero.
        method : {"euler", "dop853"}
            Keep the notebook Euler scheme or use the adaptive inference solver.

        Returns
        -------
        transported_As : list[np.ndarray]
            Transported matrix components over time.
        transported_as : list[np.ndarray]
            Transported vector components over time.
        """
        if method == "dop853":
            times = np.linspace(0, 1, num_points + 1)[1:]
            path = gaussian.parallel_transport(
                self.A, geodesic_brenier.sigma0, geodesic_brenier.brenier, t_eval=times
            )
            return list(path), [self.a] * num_points
        if method != "euler":
            raise ValueError("Expected method='euler' or 'dop853'")
        t_values = np.linspace(0, 1, num_points)
        a_0 = self.a
        A_0 = self.A # Brenier matrix at t=1
        B = geodesic_brenier.brenier # Brenier matrix at t=1
        sigma_0 = geodesic_brenier.sigma0
        # intermediate parallel transport results
        transported_as = []
        transported_As = []
        A_t = A_0.copy()
        for t in t_values:
            # Compute the parallel transport of the tangent vector along the geodesic
            M_t = geodesic_brenier.M_t(t)
            A_t, a_t = step_gauss_pt(A_t, a_0, B, M_t, sigma_0, 1/num_points)
            transported_as.append(a_t)
            transported_As.append(A_t)
        return transported_As, transported_as
