import numpy as np


class GaitScheduler:
    def __init__(self, mpc, gait):
        self.k = int(mpc["k"])
        self.control_dt = float(mpc["control_dt"])
        self.gait = int(gait["gait"])

    def get_contact(self, current_time):
        if self.gait == 0:
            return np.ones((4, self.k), dtype=int)
