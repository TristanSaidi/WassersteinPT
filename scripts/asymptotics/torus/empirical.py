"""Empirical-coupling Wasserstein parallel transport on the unit flat torus."""

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .geometry import wpt_initial
    from .periodic_kernel import fit_gradient
else:
    from geometry import wpt_initial
    from periodic_kernel import fit_gradient


def minimum_image(delta):
    """Canonical displacement in [-1/2,1/2) in each torus coordinate."""
    return delta - np.floor(delta + 0.5)


def paired_sources(source, target):
    """Return the source indices assigned to each equal-mass target.

    The source count must be an integer multiple of the target count. With k
    source atoms per target, expanding each target to k indistinguishable
    slots converts exact balanced quadratic OT into linear assignment.
    """
    n, d = source.shape
    targets = len(target)
    if not targets or n < targets or n % targets or source.shape[1:] != target.shape[1:]:
        raise ValueError("use equally shaped coordinates and an integral source-to-target ratio")
    k = n // targets
    if d == 1:
        # An optimal lifted circle matching preserves the order of particles:
        # crossing two lifted matches admits a lower squared-cost exchange.
        # The degree-one periodic lift leaves only a cyclic shift to choose.
        source_order = np.argsort(source[:, 0], kind="stable")
        target_order = np.repeat(np.argsort(target[:, 0], kind="stable"), k)
        xs = source[source_order, 0]
        doubled_ys = np.tile(target[target_order, 0], 2)
        costs = np.empty(n)
        for shift in range(n):
            displacement = minimum_image(doubled_ys[shift:shift + n] - xs)
            costs[shift] = displacement @ displacement
        shift = int(np.argmin(costs))
        # Source i goes to slot i+shift in sorted target order.
        sorted_groups = np.roll(source_order, shift).reshape(targets, k)
        groups = np.empty_like(sorted_groups)
        groups[target_order[::k]] = sorted_groups
        return groups

    # Build the exact minimum-image squared cost in row blocks to keep memory
    # close to the single dense n-by-n matrix needed by the assignment solver.
    # Column potentials from one-dimensional empirical quantile matches make
    # the dense assignment faster. Subtracting a column or row potential
    # shifts every feasible assignment by the same total cost.
    potential = np.zeros(targets)
    for j in range(d):
        order = np.argsort(target[:, j])
        knots = target[order, j]
        matched = np.sort(source[:, j]).reshape(-1, k).mean(axis=1)
        gradient = 2 * (knots - matched)
        spacing = np.diff(knots, append=knots[0] + 1)
        average = (gradient + np.roll(gradient, -1)) / 2
        increments = spacing * (average - spacing @ average)
        potential[order] += np.r_[0.0, np.cumsum(increments)[:-1]]

    cost = np.empty((n, n))
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        delta = minimum_image(target[None, :, :] - source[start:stop, None, :])
        square = np.einsum("ijk,ijk->ij", delta, delta) - potential
        square -= square.min(axis=1, keepdims=True)
        cost[start:stop] = square.repeat(k, axis=1)
    rows, slots = linear_sum_assignment(cost)
    groups = np.empty(n, dtype=int)
    groups[slots] = rows
    return groups.reshape(targets, k)


def empirical_wpt(source, target, steps, rng, ridge_factor=0.1, s=4, *, projector=fit_gradient):
    """Fit the empirical WPT arm and return a callable Eulerian endpoint field.

    The sweep uses n observations at each endpoint. The general helper also
    supports integral source-to-target ratios. Each step gets disjoint target
    groups, so the final projection includes all the paths arriving at each
    selected destination. All projections share the empirical endpoint plan.
    projector(centers, responses, ridge) must return a periodic gradient field
    callable on points of shape (number of evaluations, dimension).
    """
    source = np.asarray(source, dtype=float) % 1
    target = np.asarray(target, dtype=float) % 1
    pairs = paired_sources(source, target)
    if not 1 <= steps <= len(target):
        raise ValueError("need at least one complete target group per projection")
    d = source.shape[1]
    groups_per_step = len(target) // steps
    paths_per_target = pairs.shape[1]
    m = paths_per_target * groups_per_step
    ridge = ridge_factor * m ** (-2 * s / (2 * s + d))
    blocks = rng.permutation(len(target))[:steps * groups_per_step].reshape(steps, -1)
    model = None
    for i, block in enumerate(blocks):
        starts = source[pairs[block].ravel()]
        ends = np.repeat(target[block], paths_per_target, axis=0)
        # Exact matching gives a unique destination for each source, so its
        # conditional mean displacement is the minimum-image displacement.
        displacement = minimum_image(ends - starts)
        previous = (starts + (i / steps) * displacement) % 1
        responses = wpt_initial(previous) if i == 0 else model(previous)
        if i + 1 == steps:
            # Each source carries mass 1/n. Conditioning on its destination
            # divides by k/n, so the k incoming vectors get equal weights.
            centers = target[block]
            responses = responses.reshape(-1, paths_per_target, d).mean(axis=1)
        else:
            centers = (starts + ((i + 1) / steps) * displacement) % 1
        model = projector(centers, responses, ridge)
    return model
