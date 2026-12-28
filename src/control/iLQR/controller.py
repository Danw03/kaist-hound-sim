"""Constrained iLQR from MATLAB/iLQR/MPC/solve_iLQR.m (Xie et al., Algorithms 1-2)."""

from dataclasses import dataclass

import numpy as np

from control.mpc_controller import MPCController
from utils.rotation import skew_symmetric

from .constraints import QPIterationLimit, constrained_policy, force_constraints, solve_subqp
from .dynamics import RigidBodyDynamics


@dataclass
class Stage:
    legs: np.ndarray
    moments: np.ndarray
    dt: float
    G: np.ndarray
    h: np.ndarray


class ILQRController(MPCController):
    """Optimize k force intervals between the measured state and k future nodes."""

    def __init__(self, mpc, robot, gravity):
        super().__init__(gravity)
        self.k = int(mpc["k"])
        self.dt = float(mpc["control_dt"])
        self.weights = np.asarray(mpc["state_weights"], dtype=float)
        self.force_weight = float(mpc["force_weight"])
        self.mu = float(mpc["friction_coefficient"])
        self.fmin = float(mpc["min_normal_force"])
        self.fmax = float(mpc["max_normal_force"])
        self.opts = mpc["ilqr"]
        self._validate_config()
        self.model = RigidBodyDynamics(robot, gravity, self.opts["substeps"])
        self.constraints = [force_constraints(n, self.mu, self.fmin, self.fmax) for n in range(5)]
        self.forces = np.zeros((self.k, 4, 3))
        self.previous_time = None
        self.previous_ends = None
        self.objective = 0.
        self.iterations = 0
        self.solver_log = []

    def _validate_config(self):
        opts = self.opts
        if self.k < 1 or self.dt <= 0 or self.weights.shape != (13,) or np.any(self.weights < 0):
            raise ValueError("Expected a positive horizon, timestep and 13 nonnegative state weights.")
        if not (0 <= self.fmin < self.fmax and self.mu > 0 and self.force_weight > 0):
            raise ValueError("Invalid iLQR force limits or force weight.")
        if not np.isfinite([*self.weights, self.dt, self.fmin, self.fmax, self.mu,
                            self.force_weight, *opts.values()]).all():
            raise ValueError("Nonfinite iLQR parameters.")
        for name in ("max_iter", "substeps", "qp_max_iter", "max_trust_region_restarts"):
            minimum = 0 if name == "max_trust_region_restarts" else 1
            if not isinstance(opts[name], int) or opts[name] < minimum:
                raise ValueError(f"Invalid iLQR {name}.")
        if not (opts["alpha"] > 1 and 0 < opts["beta"] < 1 and 0 < opts["trust_region_decay"] < 1
                and 0 < opts["min_trust_region"] <= opts["trust_region"] and opts["feasibility_tolerance"] > 0
                and min(opts["regularization1"], opts["regularization2"], opts["tolerance"],
                        opts["active_tolerance"], opts["lambda_tolerance"]) >= 0):
            raise ValueError("Invalid iLQR regularization, tolerances or trust region.")

    def _warm_start(self, contact, intervals, time):
        # Shift by elapsed time. An early landing may interrupt an MPC interval.
        u = np.zeros_like(self.forces)
        count = contact.sum(axis=1)
        u[:, :, 2] = (-self.model.mass * self.gravity / np.maximum(1, count))[:, None]
        if self.previous_ends is not None and np.any(self.forces):
            elapsed = self.previous_ends[0]
            if time is not None and self.previous_time is not None:
                elapsed = time - self.previous_time
            if elapsed >= 0:
                starts = elapsed + np.r_[0., np.cumsum(intervals[:-1])]
                old = np.searchsorted(self.previous_ends, starts + 1e-9, side="right")
                valid = old < self.k
                u[valid] = self.forces[old[valid]]
        # Projection is for initialization only. All subsequent updates solve QPs.
        u[:, :, 2] = np.clip(u[:, :, 2], self.fmin, self.fmax)
        limit = self.mu * u[:, :, 2:]
        u[:, :, :2] = np.clip(u[:, :, :2], -limit, limit)
        u[~contact] = 0.
        return u

    @staticmethod
    def _cost(x, target, u, Q, R):
        return 0.5 * (np.sum(Q * (x - target)**2) + np.sum(R[:, None, None] * u**2))

    def _backward(self, x, u, target, stages, Q, R, mu1, mu2):
        Vx = Q[-1] * (x[-1] - target[-1])
        Vxx = np.diag(Q[-1])
        models = [None] * self.k
        active = set()
        opts = self.opts
        for i in reversed(range(self.k)):
            stage = stages[i]
            force = u[i, stage.legs].ravel()
            _, A, B = self.model.step(x[i], force, stage.moments, stage.dt, linearize=True)
            regularized = Vxx + mu1 * np.eye(13)
            Qx = Q[i] * (x[i] - target[i]) + A.T @ Vx
            Qxx = np.diag(Q[i]) + A.T @ regularized @ A
            if not force.size:
                Vx, Vxx = Qx, Qxx
                continue
            Qu = R[i] * force + B.T @ Vx
            Quu = (R[i] + mu2) * np.eye(force.size) + B.T @ regularized @ B
            Quu = (Quu + Quu.T) * 0.5
            np.linalg.cholesky(Quu)
            Qux = B.T @ regularized @ A
            slack = stage.h - stage.G @ force
            j, K, rows = constrained_policy(Quu, Qu, Qux, stage.G, slack,
                                            opts["active_tolerance"], opts["lambda_tolerance"])
            active.update((i, row) for row in rows)
            models[i] = Quu, Qu, Qux, slack
            # Substitute the tangent-constrained policy du = j + K dx into Q.
            Vx = Qx + K.T @ (Quu @ j + Qu) + Qux.T @ j
            Vxx = Qxx + K.T @ Quu @ K + Qux.T @ K + K.T @ Qux
            Vxx = (Vxx + Vxx.T) * 0.5
        return models, active

    def _rollout(self, initial, u, stages, nominal=None, models=None, radius=None):
        """Without local Q models this just integrates the warm start."""
        x = np.empty((self.k + 1, 13))
        x[0] = initial
        tol = self.opts["feasibility_tolerance"]
        for i, stage in enumerate(stages):
            force = u[i, stage.legs].ravel()
            if models is not None and force.size:
                H, q, Qux, slack = models[i]
                gradient = q + Qux @ (x[i] - nominal[i])
                try:
                    force += solve_subqp(H, gradient, stage.G, slack, radius, self.opts["qp_max_iter"], tol)
                except QPIterationLimit as exc:
                    raise QPIterationLimit(f"Stage {i+1}: {exc}") from exc
                if not np.isfinite(force).all() or np.any(stage.G @ force > stage.h + tol):
                    raise FloatingPointError(f"Infeasible iLQR forward step at stage {i+1}.")
                u[i, stage.legs] = force.reshape(-1, 3)
            x[i+1] = self.model.step(x[i], force, stage.moments, stage.dt)
            if not np.isfinite(x[i+1]).all():
                raise FloatingPointError(f"Nonfinite iLQR trajectory at stage {i+1}.")
        return x

    def _solve(self, initial, target, u, stages, Q, R):
        opts = self.opts
        mu1, mu2 = opts["regularization1"], opts["regularization2"]
        x = self._rollout(initial, u, stages)
        cost = self._cost(x, target, u, Q, R)
        self.solver_log = []
        previous_active = set()
        if not any(stage.legs.size for stage in stages):
            return u, cost
        for _ in range(opts["max_iter"]):
            candidate_cost = np.inf
            radius = opts["trust_region"]
            restarts = 0
            failure = None
            try:
                models, active = self._backward(x, u, target, stages, Q, R, mu1, mu2)
            except np.linalg.LinAlgError as exc:
                models, active = None, set()
                failure = str(exc)
            if models is not None:
                for restarts in range(opts["max_trust_region_restarts"] + 1):
                    trial = u.copy()
                    try:
                        predicted = self._rollout(initial, trial, stages, x, models, radius)
                    except FloatingPointError as exc:
                        smaller = radius * opts["trust_region_decay"]
                        if smaller < opts["min_trust_region"] or restarts == opts["max_trust_region_restarts"]:
                            failure = str(exc)
                            break
                        radius = smaller
                        continue
                    except (np.linalg.LinAlgError, QPIterationLimit) as exc:
                        failure = str(exc)
                        break
                    candidate_cost = self._cost(predicted, target, trial, Q, R)
                    break

            accepted = bool(np.isfinite(candidate_cost) and candidate_cost < cost)
            factor = opts["beta"] if accepted else opts["alpha"]
            self.solver_log.append({
                "J_before": cost, "J_candidate": candidate_cost, "reduction": cost - candidate_cost,
                "accepted": accepted, "backward_ok": models is not None, "failure": failure,
                "mu1_before": mu1, "mu2_before": mu2, "mu1_after": mu1*factor, "mu2_after": mu2*factor,
                "active_count": len(active), "active_added": len(active - previous_active) if self.solver_log else 0,
                "active_removed": len(previous_active - active),
                "trust_region": radius, "trust_restarts": restarts,
            })
            previous_active = active
            mu1 *= factor
            mu2 *= factor
            if accepted:
                reduction = (cost - candidate_cost) / max(1., abs(cost))
                x, u, cost = predicted, trial, candidate_cost
                if reduction <= opts["tolerance"]:
                    break
        return u, cost

    def compute_forces(self, state, reference, contact_sequence, lever_arms, intervals=None):
        contact = np.asarray(contact_sequence, dtype=bool).T
        if contact.shape != (self.k, 4) or reference.shape != (13, self.k) or lever_arms.shape != (self.k, 4, 3):
            raise ValueError("Expected contact (4, k), reference (13, k), lever arms (k, 4, 3).")
        if intervals is None:
            intervals = np.full(self.k, self.dt)
        dt = np.asarray(intervals, dtype=float)
        if dt.shape != (self.k,) or not np.all(np.isfinite(dt) & (dt > 0)):
            raise ValueError("Expected one finite, positive duration per prediction step.")
        initial = self.get_current_state(state)
        if not (np.isfinite(initial).all() and np.isfinite(reference).all() and np.isfinite(lever_arms).all()):
            raise ValueError("Nonfinite iLQR state, reference or lever arms.")
        # MATLAB genRef includes the current node. Python supplies future endpoints only.
        target = np.vstack((initial, reference.T))
        target[0, [0, 1, 6, 7, 11]] = 0.
        target[0, 5] = reference[5, 0]
        scale = dt / self.dt
        Q = np.r_[1., scale][:, None] * self.weights
        R = scale * self.force_weight
        stages = []
        for mask, arms, interval in zip(contact, lever_arms, dt):
            legs = np.flatnonzero(mask)
            moments = np.hstack([skew_symmetric(arms[j]) for j in legs]) if legs.size else np.empty((3, 0))
            stages.append(Stage(legs, moments, interval, *self.constraints[len(legs)]))

        u = self._warm_start(contact, dt, state.get("time"))
        self.forces, self.objective = self._solve(initial, target, u, stages, Q, R)
        self.iterations = len(self.solver_log)
        self.previous_ends = np.cumsum(dt)
        self.previous_time = state.get("time")
        return self.forces[0].copy()
