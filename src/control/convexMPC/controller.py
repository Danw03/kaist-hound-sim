import numpy as np
import osqp
from scipy import sparse

from control.mpc_controller import MPCController


class ConvexMPCController(MPCController):
    def __init__(self, model, mpc):
        self.model = model

        self.k = int(mpc["k"])
        self.control_dt = float(mpc["control_dt"])

        self.state_weights = np.asarray(
            mpc["state_weights"], dtype=float
        ).reshape(13)
        self.force_weight = float(mpc["force_weight"])

        self.body_inertia = np.asarray(
            mpc["body_inertia"], dtype=float
        ).reshape(3, 3)
        self.mu = float(mpc["friction_coefficient"])
        self.fz_min = float(mpc["min_normal_force"])
        self.fz_max = float(mpc["max_normal_force"])

        base_id = model.body("trunk").id
        self.mass = float(model.body_subtreemass[base_id])
        self.gravity = float(model.opt.gravity[2])

        self.previous_solution = None
        self.status = "not solved"
        self.objective = np.nan
        self.solve_time = np.nan

    def compute_forces(self, state, Xref, contact_sequence):
        Xref = np.asarray(Xref, dtype=float)
        contact_sequence = np.asarray(contact_sequence, dtype=int)

        if Xref.shape != (13, self.k):
            raise ValueError(
                f"Xref must have shape (13, {self.k}), "
                f"but got {Xref.shape}."
            )
        if contact_sequence.shape != (4, self.k):
            raise ValueError(
                f"contact_sequence must have shape (4, {self.k}), "
                f"but got {contact_sequence.shape}."
            )
        if not np.all((contact_sequence == 0) | (contact_sequence == 1)):
            raise ValueError("contact_sequence must contain only 0 or 1.")

        active_contact_count = int(np.count_nonzero(contact_sequence))
        if active_contact_count == 0:
            self.previous_solution = None
            self.status = "no active contacts"
            self.objective = 0.0
            self.solve_time = 0.0
            return np.zeros((4, 3))

        Xc = self.get_current_state(state)
        lever_arms = self.get_lever_arms(state, Xref)

        H, g = self.get_qp(
            Xc,
            Xref,
            lever_arms,
            contact_sequence,
        )
        A_ineq, b_ineq, lb, ub = self.get_constraints(
            contact_sequence
        )

        Uopt = self.solve(H, g, A_ineq, b_ineq, lb, ub)

        return self.expand_current_forces(
            Uopt,
            contact_sequence[:, 0],
        )

    def get_current_state(self, state):
        return np.concatenate([
            state["rpy"],
            state["position"],
            state["angular_velocity"],
            state["linear_velocity"],
            [self.gravity],
        ])

    def get_lever_arms(self, state, Xref):
        """Return foot contact positions relative to the reference COM."""
        foot_positions_world = np.asarray(
            state["foot_positions_world"], dtype=float
        ).copy()

        # The HOUND feet are spheres. On the flat world their contact points
        # lie on z=0, as in the MATLAB get_R implementation.
        foot_positions_world[:, 2] = 0.0

        lever_arms = np.zeros((self.k, 4, 3))

        for horizon_idx in range(self.k):
            reference_position = Xref[3:6, horizon_idx]

            for leg in range(4):
                lever_arms[horizon_idx, leg] = (
                    foot_positions_world[leg] - reference_position
                )

        return lever_arms

    def get_a(self, Xref):
        A = np.zeros((13, 13))

        A[3:6, 9:12] = np.eye(3)
        A[11, 12] = 1.0

        average_yaw = float(np.mean(Xref[2]))
        A[0:3, 6:9] = self.rotation_z(average_yaw).T

        return A

    def get_b(self, Xref, lever_arms, horizon_idx, contact_sequence):
        yaw = float(Xref[2, horizon_idx])
        rotation = self.rotation_z(yaw)
        inertia_world = rotation @ self.body_inertia @ rotation.T

        active_legs = np.flatnonzero(contact_sequence[:, horizon_idx])
        B = np.zeros((13, 3 * len(active_legs)))

        for active_idx, leg in enumerate(active_legs):
            cols = slice(3 * active_idx, 3 * active_idx + 3)
            r = lever_arms[horizon_idx, leg]

            B[6:9, cols] = np.linalg.solve(
                inertia_world,
                self.skew_symmetric(r),
            )
            B[9:12, cols] = np.eye(3) / self.mass

        return B

    def get_qp(self, Xc, Xref, lever_arms, contact_sequence):
        active_contact_count = int(np.count_nonzero(contact_sequence))

        Aqp = np.zeros((13 * self.k, 13))
        Bqp = np.zeros((13 * self.k, 3 * active_contact_count))

        Ac = self.get_a(Xref)
        Ad = np.eye(13) + Ac * self.control_dt
        power_Ad = Ad.copy()

        column_start = 0

        for horizon_idx in range(self.k):
            rows = slice(13 * horizon_idx, 13 * (horizon_idx + 1))
            Aqp[rows] = power_Ad

            active_legs = np.flatnonzero(
                contact_sequence[:, horizon_idx]
            )
            column_count = 3 * len(active_legs)

            if column_count > 0:
                Bc = self.get_b(
                    Xref,
                    lever_arms,
                    horizon_idx,
                    contact_sequence,
                )
                Bd = Bc * self.control_dt

                cols = slice(
                    column_start,
                    column_start + column_count,
                )
                Bqp[rows, cols] = Bd

                for future_idx in range(horizon_idx + 1, self.k):
                    future_rows = slice(
                        13 * future_idx,
                        13 * (future_idx + 1),
                    )
                    previous_rows = slice(
                        13 * (future_idx - 1),
                        13 * future_idx,
                    )
                    Bqp[future_rows, cols] = (
                        Ad @ Bqp[previous_rows, cols]
                    )

                column_start += column_count

            power_Ad = power_Ad @ Ad

        Q = np.diag(self.state_weights)
        L = np.kron(np.eye(self.k), Q)
        K = self.force_weight * np.eye(3 * active_contact_count)

        Xref_vector = Xref.T.reshape(13 * self.k)

        H = 2.0 * (Bqp.T @ L @ Bqp + K)
        g = 2.0 * Bqp.T @ L @ (Aqp @ Xc - Xref_vector)

        H = 0.5 * (H + H.T)

        return H, g

    def get_constraints(self, contact_sequence):
        active_contact_count = int(np.count_nonzero(contact_sequence))

        A_ineq = np.zeros(
            (4 * active_contact_count, 3 * active_contact_count)
        )
        b_ineq = np.zeros(4 * active_contact_count)
        lb = np.zeros(3 * active_contact_count)
        ub = np.zeros(3 * active_contact_count)

        A_foot = np.array([
            [1.0, 0.0, -self.mu],
            [-1.0, 0.0, -self.mu],
            [0.0, 1.0, -self.mu],
            [0.0, -1.0, -self.mu],
        ])

        active_idx = 0

        for horizon_idx in range(self.k):
            active_legs = np.flatnonzero(
                contact_sequence[:, horizon_idx]
            )

            for _leg in active_legs:
                rows = slice(4 * active_idx, 4 * active_idx + 4)
                cols = slice(3 * active_idx, 3 * active_idx + 3)

                A_ineq[rows, cols] = A_foot
                lb[cols] = [-np.inf, -np.inf, self.fz_min]
                ub[cols] = [np.inf, np.inf, self.fz_max]

                active_idx += 1

        return A_ineq, b_ineq, lb, ub

    def solve(self, H, g, A_ineq, b_ineq, lb, ub):
        variable_count = H.shape[0]

        A_osqp = sparse.vstack([
            sparse.csc_matrix(A_ineq),
            sparse.eye(variable_count, format="csc"),
        ], format="csc")

        lower_osqp = np.concatenate([
            np.full(A_ineq.shape[0], -np.inf),
            lb,
        ])
        upper_osqp = np.concatenate([
            b_ineq,
            ub,
        ])

        solver = osqp.OSQP()
        solver.setup(
            P=sparse.csc_matrix(np.triu(H)),
            q=g,
            A=A_osqp,
            l=lower_osqp,
            u=upper_osqp,
            verbose=False,
            polishing=False,
            warm_starting=True,
        )

        if (
            self.previous_solution is not None
            and self.previous_solution.size == variable_count
        ):
            solver.warm_start(x=self.previous_solution)

        result = solver.solve()

        self.status = result.info.status
        self.objective = float(result.info.obj_val)
        self.solve_time = float(result.info.run_time)

        if result.info.status_val not in (1, 2):
            raise RuntimeError(
                f"OSQP failed with status: {result.info.status}"
            )

        self.previous_solution = result.x.copy()
        return result.x

    @staticmethod
    def expand_current_forces(Uopt, current_contact):
        forces_world = np.zeros((4, 3))
        active_legs = np.flatnonzero(current_contact)

        required_count = 3 * len(active_legs)
        if Uopt.size < required_count:
            raise ValueError(
                f"Uopt needs at least {required_count} values, "
                f"but got {Uopt.size}."
            )

        for active_idx, leg in enumerate(active_legs):
            cols = slice(3 * active_idx, 3 * active_idx + 3)
            forces_world[leg] = Uopt[cols]

        return forces_world

    @staticmethod
    def rotation_z(yaw):
        cosine = np.cos(yaw)
        sine = np.sin(yaw)

        return np.array([
            [cosine, -sine, 0.0],
            [sine, cosine, 0.0],
            [0.0, 0.0, 1.0],
        ])

    @staticmethod
    def skew_symmetric(vector):
        x, y, z = vector

        return np.array([
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ])
