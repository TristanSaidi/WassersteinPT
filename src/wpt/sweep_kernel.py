"""Matérn radial derivatives and mixed Hessian blocks."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import k0, k1


def radial_terms(left, right, p, length):
    """Return A and B for mixed derivatives A I - B (x-y)(x-y)^T."""
    scale_squared = 2 * p / length**2
    square = scale_squared * cdist(left, right, "sqeuclidean")
    radius = np.sqrt(square)
    radius[radius == 0] = 1.0  # scaled Bessel limits at zero are set below
    order_one = radius * k1(radius)
    order_two = order_one + 0.5 * square * k0(radius)
    order_one[square == 0] = 1.0
    order_two[square == 0] = 1.0
    # Successive terms are normalized Matérn profiles z^k K_k(z)/(2^(k-1) Gamma(k)).
    previous, current = order_one, order_two
    for k in range(3, p):
        previous, current = current, current + (square / (4 * (k - 1) * (k - 2))) * previous
    a = current * (scale_squared / (2 * (p - 1)))
    b = previous * (scale_squared**2 / (4 * (p - 1) * (p - 2)))
    return a, b


def gradient_matrix(left, right, p, length):
    """Build a rectangular mixed Hessian using bounded row chunks."""
    d = left.shape[1]
    matrix = np.empty((len(left) * d, len(right) * d), dtype=float, order="F")
    for start in range(0, len(left), 64):
        stop = min(start + 64, len(left))
        a, b = radial_terms(left[start:stop], right, p, length)
        delta = left[start:stop, None, :] - right[None, :, :]
        blocks = -np.einsum("ij,ija,ijb->iajb", b, delta, delta)
        for axis in range(d):
            blocks[:, axis, :, axis] += a
        matrix[start * d : stop * d] = blocks.reshape((stop - start) * d, -1)
    return matrix
