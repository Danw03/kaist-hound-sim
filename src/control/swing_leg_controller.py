import numpy as np

from utils.rotation import skew_symmetric


class SwingLegController:
    """Plan in world coordinates, track in trunk coordinates (Eqs. 1-3)."""

    def __init__(self, config, height):
        omega = np.asarray(config["natural_frequency"], dtype=float)
        self.kd = np.asarray(config["kd_cartesian"], dtype=float)
        for gain in (omega, self.kd):
            if gain.shape != (3,) or not np.all(np.isfinite(gain)) or np.any(gain <= 0):
                raise ValueError("Swing frequencies and damping must be three positive values.")
        self.omega_squared = omega**2
        self.touchdown_depth = float(config["touchdown_depth"])
        self.search_speed = float(config["search_speed"])
        if not np.isfinite([height, self.touchdown_depth, self.search_speed]).all() or min(
                height, self.touchdown_depth, self.search_speed) < 0:
            raise ValueError("Swing height, depth and search speed must be finite and nonnegative.")
        self.height = height
        self.start = np.zeros((4, 3))
        self.target = np.zeros((4, 3))
        self.reference = np.full((4, 3), np.nan)
        self.liftoff = np.zeros(4)
        self.duration = np.zeros(4)

    def begin(self, state, leg, duration, ground_center_z):
        self.start[leg] = state["foot_positions_world"][leg]
        # Remove the penetration of MuJoCo's compliant contact at liftoff.
        self.start[leg, 2] = max(self.start[leg, 2], ground_center_z)
        self.liftoff[leg] = state["time"]
        self.duration[leg] = duration

    def trajectory(self, leg, time):
        duration = self.duration[leg]
        elapsed = time - self.liftoff[leg]
        if elapsed >= duration:
            # If contact is late, continue down until the contact event.
            velocity = np.array([0., 0., -self.search_speed])
            return self.target[leg] + velocity * (elapsed - duration), velocity, np.zeros(3)
        phase = max(elapsed / duration, 0.0)
        delta = self.target[leg] - self.start[leg]
        position = self.start[leg] + phase**2 * (3 - 2 * phase) * delta
        velocity = 6 * phase * (1 - phase) * delta / duration
        acceleration = (6 - 12 * phase) * delta / duration**2
        # Smooth clearance bump with zero endpoint velocities.
        position[2] += 16 * self.height * phase**2 * (1 - phase)**2
        velocity[2] += 32 * self.height * phase * (1 - phase) * (1 - 2 * phase) / duration
        acceleration[2] += 32 * self.height * (1 - 6 * phase + 6 * phase**2) / duration**2
        return position, velocity, acceleration

    @staticmethod
    def body_reference(state, position, velocity, acceleration):
        # Differentiate R.T @ (p_world - x_base) with locally constant base
        # velocity and angular rate. Do not feed measured impact accelerations
        # into the desired acceleration.
        rot = state["rotation"].T
        base_v = state["base_velocity"]
        omega = skew_symmetric(base_v[3:])
        p = rot @ (position - state["trunk_position"])
        v = rot @ (velocity - base_v[:3]) - omega @ p
        a = rot @ acceleration - omega @ (2 * v + omega @ p)
        return p, v, a

    @staticmethod
    def operational_inertia(jacobian, inertia):
        inverse = jacobian @ np.linalg.solve(inertia, jacobian.T)
        # At a straight knee only invert the controllable directions.
        return np.linalg.pinv(inverse, hermitian=True, rcond=1e-8)

    def compute_torque(self, state, leg):
        target = self.trajectory(leg, state["time"])
        self.reference[leg] = target[0]
        p_ref, v_ref, a_ref = self.body_reference(state, *target)
        rot = state["rotation"].T
        jacobian = rot @ state["foot_jacobians_world"][leg]
        position = rot @ (state["foot_positions_world"][leg] - state["trunk_position"])
        velocity = jacobian @ state["dq"][leg]
        mass = self.operational_inertia(jacobian, state["leg_inertia"][leg])
        kp = self.omega_squared * mass.diagonal()
        feedback = kp * (p_ref - position) + self.kd * (v_ref - velocity)
        feedforward = mass @ (a_ref - state["jdot_dq_body"][leg])
        return jacobian.T @ (feedback + feedforward) + state["leg_bias"][leg]
