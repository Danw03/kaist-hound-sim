import numpy as np


class ReferenceGenerator:
    def __init__(self, mpc, gait, gravity):
        self.k = int(mpc["k"])
        self.control_dt = float(mpc["control_dt"])
        self.gait = int(gait["gait"])
        self.gravity = float(gravity)

        self.height_ref = None

    def generate_reference(self, state):
        if self.height_ref is None:
            self.height_ref = float(state["position"][2])

        Xref = np.zeros((13, self.k))

        Xc_base = np.concatenate([
            state["rpy"],
            state["position"],
            state["angular_velocity"],
            state["linear_velocity"],
            [self.gravity],
        ])

        Xc_base[0:3] = 0.0
        Xc_base[5] = self.height_ref
        Xc_base[6:12] = 0.0

        for step in range(self.k):
            Xref[:, step] = Xc_base

        return Xref