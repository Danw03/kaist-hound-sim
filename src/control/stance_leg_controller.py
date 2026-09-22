import numpy as np


class StanceLegController:
    """Cartesian PD for one foot; positions, velocities and J share a frame."""

    def __init__(self, config):
        self.kp = np.asarray(config["kp_cartesian"], dtype=float).copy()
        self.kd = np.asarray(config["kd_cartesian"], dtype=float).copy()
        for gain in (self.kp, self.kd):
            if gain.shape != (3,) or not np.all(np.isfinite(gain)) or np.any(gain < 0):
                raise ValueError("Cartesian PD gains must be three finite, nonnegative values.")

    def compute_torque(
        self,
        foot_jacobian_world,
        foot_position_world,
        foot_velocity_world,
        desired_foot_position_world,
        desired_foot_velocity_world=None,
    ):
        """Return [roll, hip, knee] torque in Nm.

        F_pd = Kp * (p_des - p) + Kd * (v_des - v)
        tau = J.T @ F_pd

        F_pd acts on the foot, hence the positive Jacobian-transpose sign.
        It is not a ground reaction force. This is PD only, without gravity
        compensation or ground-force feedforward. Clipping belongs to the simulator.
        """
        jacobian = np.asarray(foot_jacobian_world, dtype=float)
        position = np.asarray(foot_position_world, dtype=float)
        velocity = np.asarray(foot_velocity_world, dtype=float)
        desired_position = np.asarray(desired_foot_position_world, dtype=float)
        desired_velocity = (
            np.zeros(3) if desired_foot_velocity_world is None
            else np.asarray(desired_foot_velocity_world, dtype=float)
        )
        if jacobian.shape != (3, 3) or any(
            value.shape != (3,)
            for value in (position, velocity, desired_position, desired_velocity)
        ):
            raise ValueError("Expected a (3, 3) Jacobian and (3,) foot vectors.")
        if not all(np.all(np.isfinite(value)) for value in (
            jacobian, position, velocity, desired_position, desired_velocity
        )):
            raise ValueError("Foot PD inputs must be finite.")

        force = self.kp * (desired_position - position)
        force += self.kd * (desired_velocity - velocity)
        return jacobian.T @ force
