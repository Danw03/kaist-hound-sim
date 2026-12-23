import numpy as np

from utils.rotation import rotation_z


class FootstepPlanner:
    """Eq. (33) with the Hound hip geometry and measured stance contacts."""

    def __init__(self, hip_offsets, stance_time, ground_z):
        self.hip_offsets = np.asarray(hip_offsets, dtype=float)
        self.stance_time = stance_time
        self.ground_z = ground_z

    def get_lever_arms(self, state, reference, contact):
        """World-frame contact arms at the start of each interval, (k, 4, 3)."""
        contact = np.asarray(contact, dtype=bool)
        feet = state["foot_positions_world"].copy()
        feet[:, 2] = self.ground_z
        com = state["position"]
        arms = np.empty((reference.shape[1], 4, 3))
        for step, target in enumerate(reference.T):
            swing = ~contact[:, step]
            if swing.any():
                hips = self.hip_offsets[swing] @ rotation_z(target[2]).T
                velocity = target[9:11]
                feet[swing, :2] = target[3:5] + hips[:, :2] + 0.5 * self.stance_time * velocity
            arms[step] = feet - com
            com = target[3:6]
        return arms
