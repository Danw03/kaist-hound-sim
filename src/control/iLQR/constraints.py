"""Small dense QPs for MATLAB solve_constrained_policy and the forward pass."""

import numpy as np


class QPIterationLimit(RuntimeError):
    """The current trial must be rejected, but the nominal forces are feasible."""


def force_constraints(count, mu, fmin, fmax):
    """G u <= h, with only the stance legs in u."""
    foot = np.array([[1., 0., -mu], [-1., 0., -mu], [0., 1., -mu],
                     [0., -1., -mu], [0., 0., 1.], [0., 0., -1.]])
    return np.kron(np.eye(count), foot), np.tile([0., 0., 0., 0., fmax, -fmin], count)


def _kkt(H, gradient, C, bounds):
    """Equality constrained minimizer and multipliers, for one or more RHS."""
    if not len(C):
        return np.linalg.solve(H, -gradient), np.empty(0)
    n = len(H)
    lhs = np.zeros((n + len(C), n + len(C)))
    lhs[:n, :n] = H
    lhs[n:, :n] = C
    lhs[:n, n:] = C.T
    rhs = np.concatenate((-gradient, bounds))
    try:
        solution = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        # The friction pyramid can have redundant faces at fmin = 0.
        solution = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return solution[:n], solution[n:]


def constrained_policy(H, q, Qux, G, slack, active_tol, lambda_tol):
    """Algorithm 1. Keep positive multipliers, then impose G_active du = 0."""
    candidates = np.flatnonzero(slack <= active_tol)
    if candidates.size:
        _, multipliers = _kkt(H, q, G[candidates], np.zeros(candidates.size))
        candidates = candidates[multipliers > lambda_tol]
    gradient = np.column_stack((q, Qux))
    policy, _ = _kkt(H, gradient, G[candidates], np.zeros((len(candidates), gradient.shape[1])))
    return policy[:, 0], policy[:, 1:], candidates


def solve_subqp(H, gradient, G, slack, radius, max_iter, tol):
    """Algorithm 2. Primal active-set solve starting at the feasible zero step."""
    n = len(H)
    step = np.zeros(n)
    # Avoid building box constraints on the common unconstrained path.
    target = np.linalg.solve(H, -gradient)
    if np.max(np.abs(target)) <= radius and np.all(G @ target <= slack + tol):
        return target

    A = np.vstack((G, np.eye(n), -np.eye(n)))
    b = np.concatenate((np.maximum(slack, 0.), np.full(2*n, radius)))
    active = np.zeros(len(b), dtype=bool)
    for iteration in range(max_iter):
        # The first equality-free minimizer was already computed above.
        if iteration:
            target, multipliers = _kkt(H, gradient, A[active], b[active])
        # Stop at the first new face crossed on the way to the minimizer.
        blocking = ~active & (A @ target > b + tol)
        if blocking.any():
            rows = np.flatnonzero(blocking)
            direction = target - step
            fractions = (b[rows] - A[rows] @ step) / (A[rows] @ direction)
            first = np.argmin(fractions)
            step += max(0., fractions[first]) * direction
            active[rows[first]] = True
        elif active.any() and multipliers.min() < -1e-12:
            step = target
            active[np.flatnonzero(active)[multipliers.argmin()]] = False
        else:
            return target
    raise QPIterationLimit("iLQR stage QP exceeded qp_max_iter.")
