import numpy as np


class SwingLegController:
    """Track a swing between world-frame foot-center positions."""

    def __init__(self, config, height):
        self.kp = np.asarray(config["kp_cartesian"], dtype=float)
        self.kd = np.asarray(config["kd_cartesian"], dtype=float)
        for gain in (self.kp, self.kd):
            if gain.shape != (3,) or not np.all(np.isfinite(gain)) or np.any(gain < 0):
                raise ValueError("Cartesian PD gains must be three finite nonnegative values.")
        self.height = height
        self.start = np.zeros((4, 3))
        self.target = np.zeros((4, 3))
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
        phase = np.clip((time - self.liftoff[leg]) / duration, 0.0, 1.0)
        delta = self.target[leg] - self.start[leg]
        position = self.start[leg] + phase**2 * (3 - 2 * phase) * delta
        velocity = 6 * phase * (1 - phase) * delta / duration
        acceleration = (6 - 12 * phase) * delta / duration**2
        # Zero vertical velocity at both endpoints and at mid-swing.
        position[2] += 16 * self.height * phase**2 * (1 - phase)**2
        velocity[2] += 32 * self.height * phase * (1 - phase) * (1 - 2 * phase) / duration
        acceleration[2] += 32 * self.height * (1 - 6 * phase + 6 * phase**2) / duration**2
        return position, velocity, acceleration

    def compute_torque(self, state, leg):
        position, velocity, acceleration = self.trajectory(leg, state["time"])
        force = self.kp * (position - state["foot_positions_world"][leg])
        force += self.kd * (velocity - state["foot_velocities_world"][leg])
        jacobian = state["foot_jacobians_world"][leg]
        # Fixed-base feedforward, damped near a straight knee.
        ddq = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(3), acceleration)
        feedforward = state["leg_inertia"][leg] @ ddq + state["joint_bias"][leg]
        return jacobian.T @ force + feedforward
