import numpy as np


class StanceLegController:
    """Track the planned ground-on-robot force at a stance contact."""

    def __init__(self, config):
        self.kd = np.asarray(config["kd_joint"], dtype=float)
        if self.kd.shape != (3,) or not np.all(np.isfinite(self.kd)) or np.any(self.kd < 0):
            raise ValueError("Joint damping must be three finite nonnegative values.")

    def compute_torque(self, state, leg, force_world):
        jacobian = state["contact_jacobians_world"][leg]
        # The actuator supplies the opposite of the ground reaction torque.
        return state["joint_bias"][leg] - jacobian.T @ force_world - self.kd * state["dq"][leg]
