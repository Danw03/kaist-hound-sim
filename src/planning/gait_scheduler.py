import numpy as np


GAIT_NAMES = ("stand", "trot", "pronk", "bound", "gallop", "pace")


class GaitScheduler:
    """MATLAB get_Contact. Rows are FL, FR, RL, RR. Column 0 is now."""

    def __init__(self, mpc, gait):
        self.k = int(mpc["k"])
        self.dt = float(mpc["control_dt"])
        self.gait = int(gait["gait"])
        if self.gait not in range(len(GAIT_NAMES)):
            raise ValueError("Unknown gait id")
        stance = float(gait["t_stance"])
        swing = float(gait["t_swing"])
        if self.gait and (min(stance, swing) < self.dt or swing > (self.k - 1) * self.dt):
            raise ValueError("Each phase must span an MPC step and touchdown must fit the horizon.")
        half = (stance + swing) / 2
        offsets = (
            [0, 0, 0, 0],
            [0, half, half, 0],
            [0, 0, 0, 0],
            [0, 0, half, half],
            [0, stance / 2, half, half + stance / 2],
            [0, half, 0, half],
        )
        # MATLAB rounds to 0.1 ms. Use integer ticks so that 0.3 s wraps
        # exactly at a 0.1 + 0.2 s period, including after many cycles.
        self.stance = round(stance * 10000)
        self.period = round((stance + swing) * 10000)
        times = np.asarray(offsets[self.gait])[:, None] + np.arange(self.k) * self.dt
        self.ticks = np.rint(times * 10000).astype(int)

    def get_contact(self, current_time):
        if self.gait == 0:
            return np.ones((4, self.k), dtype=bool)
        phase = (round(current_time * 10000) + self.ticks) % self.period
        return phase < self.stance
