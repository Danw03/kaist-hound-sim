import numpy as np

from utils.rotation import rotation_z


class ReferenceGenerator:
    """Generate MATLAB's 13 x k target states at t + dt through t + k*dt."""

    def __init__(self, mpc, gait, gravity):
        self.k = int(mpc["k"])
        self.dt = float(mpc["control_dt"])
        self.velocity = np.asarray(gait["v_des"][:2], dtype=float)
        self.yaw_rate = np.deg2rad(gait["w_des"])
        self.max_acceleration = float(gait["a_des"])
        self.max_yaw_acceleration = np.deg2rad(gait["alpha_des"])
        self.gravity = gravity
        self.initial_height = None

    def generate_reference(self, state, intervals=None):
        if self.initial_height is None:
            self.initial_height = state["position"][2]

        if intervals is None:
            intervals = np.full(self.k, self.dt)
        ref = np.zeros((13, len(intervals)))
        ref[12] = self.gravity
        ref[5] = self.initial_height

        # Recalculate the horizontal trajectory from the measured COM.
        yaw = state["rpy"][2]
        rate = state["angular_velocity"][2]
        position = state["position"][:2].copy()
        velocity = state["linear_velocity"][:2].copy()
        for step, dt in enumerate(intervals):
            alpha = np.clip((self.yaw_rate - rate) / dt,
                            -self.max_yaw_acceleration, self.max_yaw_acceleration)
            heading = yaw if self.yaw_rate else 0.0
            target = rotation_z(heading)[:2, :2] @ self.velocity
            acceleration = (target - velocity) / dt
            magnitude = np.linalg.norm(acceleration)
            if magnitude > self.max_acceleration:
                acceleration *= self.max_acceleration / magnitude

            position += (velocity + 0.5 * acceleration * dt) * dt
            velocity += acceleration * dt
            yaw += (rate + 0.5 * alpha * dt) * dt
            rate += alpha * dt
            ref[2, step] = yaw if self.yaw_rate else 0.0
            ref[3:5, step] = position
            ref[8, step] = rate
            ref[9:11, step] = velocity
        return ref
