from abc import ABC, abstractmethod

import numpy as np


class MPCController(ABC):
    def __init__(self, gravity):
        self.gravity = float(gravity)

    def get_current_state(self, state):
        return np.concatenate((
            state["rpy"], state["position"], state["angular_velocity"],
            state["linear_velocity"], [self.gravity],
        ))

    @abstractmethod
    def compute_forces(self, state, reference, contact_sequence, lever_arms, intervals=None):
        """Return (4, 3) world-frame ground reaction forces in FL, FR, RL, RR order."""
