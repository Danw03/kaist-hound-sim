import numpy as np
import osqp
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from control.mpc_controller import MPCController
from utils.rotation import rotation_z, skew_symmetric


class ConvexMPCController(MPCController):
    """Di Carlo et al., Eqs. (25)-(32), condensed over active contacts."""

    def __init__(self, mpc, robot, gravity):
        super().__init__(gravity)
        self.k = int(mpc["k"])
        self.dt = float(mpc["control_dt"])
        self.mass = float(robot["mass"])
        self.inertia = np.asarray(robot["body_inertia"], dtype=float)
        self.weights = np.tile(np.asarray(mpc["state_weights"], dtype=float), self.k)
        self.force_weight = float(mpc["force_weight"])
        self.mu = float(mpc["friction_coefficient"])
        self.fz_min = float(mpc["min_normal_force"])
        self.fz_max = float(mpc["max_normal_force"])
        if self.force_weight <= 0 or np.any(self.weights < 0):
            raise ValueError("Expected positive force weight and nonnegative state weights.")
        if not (0 <= self.fz_min < self.fz_max and self.mu > 0):
            raise ValueError("Invalid ground force limits.")
        self.forces = np.zeros((self.k, 4, 3))
        self.objective = 0.0
        self.iterations = 0

    def compute_forces(self, state, reference, contact_sequence, lever_arms, intervals=None):
        contact = np.asarray(contact_sequence, dtype=bool)
        if contact.shape != (4, self.k) or reference.shape != (13, self.k):
            raise ValueError("Expected contact (4, k) and reference (13, k).")
        if lever_arms.shape != (self.k, 4, 3):
            raise ValueError("Expected lever arms (k, 4, 3).")

        self.forces.fill(0.0)
        self.iterations = 0
        self.objective = 0.0
        if contact.any():
            current = self.get_current_state(state)
            H, g = self.get_qp(current, reference, lever_arms, contact, intervals)
            solution = self.solve(H, g)
            # MATLAB expandForceVector, in time-major then FL, FR, RL, RR order.
            self.forces[contact.T] = solution.reshape(-1, 3)
            self.objective = float(0.5 * solution @ H @ solution + g @ solution)
        return self.forces[0].copy()

    @staticmethod
    def get_a(reference):
        A = np.zeros((13, 13))
        A[:3, 6:9] = rotation_z(np.mean(reference[2])).T
        A[3:6, 9:12] = np.eye(3)
        A[11, 12] = 1.0
        return A

    def get_b(self, yaw, active_arms):
        rotation = rotation_z(yaw)
        inertia_world = rotation @ self.inertia @ rotation.T
        B = np.zeros((13, 3 * len(active_arms)))
        moments = np.hstack([skew_symmetric(arm) for arm in active_arms])
        B[6:9] = np.linalg.solve(inertia_world, moments)
        B[9:12] = np.tile(np.eye(3) / self.mass, len(active_arms))
        return B

    def get_qp(self, current, reference, lever_arms, contact, intervals=None):
        contact = np.asarray(contact, dtype=bool)
        if intervals is None:
            intervals = np.full(self.k, self.dt)
        intervals = np.asarray(intervals, dtype=float)
        if intervals.shape != (self.k,) or not np.all(np.isfinite(intervals) & (intervals > 0)):
            raise ValueError("Expected one finite, positive duration per prediction step.")
        A = self.get_a(reference)
        identity = np.eye(13)
        n_inputs = 3 * np.count_nonzero(contact)
        Bqp = np.zeros((self.k, 13, n_inputs))
        error = np.empty((self.k, 13))
        unforced = current
        col = 0
        for step, dt in enumerate(intervals):
            # Exact zero-order hold for this SRB model: A^3 = 0 and A^2 B = 0.
            # Thus exp(A dt) = I + G A and the discrete input matrix is G B.
            G = dt * (identity + 0.5 * dt * A)
            Ad = identity + G @ A
            unforced = Ad @ unforced
            error[step] = unforced - reference[:, step]
            if step:
                Bqp[step, :, :col] = Ad @ Bqp[step - 1, :, :col]
            active_arms = lever_arms[step, contact[:, step]]
            if len(active_arms):
                yaw = current[2] if step == 0 else reference[2, step - 1]
                Bd = G @ self.get_b(yaw, active_arms)
                Bqp[step, :, col:col + Bd.shape[1]] = Bd
                col += Bd.shape[1]

        Bqp = Bqp.reshape(13 * self.k, n_inputs)
        # Give short intervals their share of both costs. Unit scale recovers
        # the MATLAB fixed-period QP, with the same weights for every gait.
        scale = intervals / self.dt
        weighted = 2 * Bqp.T * (self.weights * np.repeat(scale, 13))
        H = weighted @ Bqp
        H[np.diag_indices(n_inputs)] += 2 * self.force_weight * np.repeat(scale, 3 * contact.sum(axis=0))
        g = weighted @ error.ravel()
        return (H + H.T) * 0.5, g

    def get_constraints(self, count):
        # Per-foot pyramidal friction and normal-force bounds in OSQP form.
        foot = np.array([[1, 0, -self.mu], [-1, 0, -self.mu],
                         [0, 1, -self.mu], [0, -1, -self.mu], [0, 0, 1]])
        matrix = sparse.kron(sparse.eye(count), foot, format="csc")
        lower = np.tile([-np.inf, -np.inf, -np.inf, -np.inf, self.fz_min], count)
        upper = np.tile([0, 0, 0, 0, self.fz_max], count)
        return matrix, lower, upper

    def solve(self, H, g):
        # A feasible unconstrained minimizer is already the exact QP solution.
        solution = cho_solve(cho_factor(H), -g)
        f = solution.reshape(-1, 3)
        if (np.all(f[:, 2] >= self.fz_min) and np.all(f[:, 2] <= self.fz_max)
                and np.all(np.abs(f[:, :2]) <= self.mu * f[:, 2:])):
            return solution

        matrix, lower, upper = self.get_constraints(len(f))
        solver = osqp.OSQP()
        solver.setup(P=sparse.csc_matrix(np.triu(H)), q=g, A=matrix, l=lower, u=upper,
                     verbose=False, eps_abs=1e-9, eps_rel=1e-9, polishing=True)
        solver.warm_start(x=solution)
        result = solver.solve(raise_error=False)
        if result.info.status_val != 1 or not np.all(np.isfinite(result.x)):
            raise RuntimeError(f"ConvexMPC QP failed: {result.info.status}")
        self.iterations = result.info.iter
        return result.x
