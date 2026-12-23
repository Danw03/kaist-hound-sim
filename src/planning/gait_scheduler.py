import numpy as np


# Keep the MATLAB gait IDs, numbered from 1.
GAIT_NAMES = ("trot", "pronk", "bound", "gallop", "pace")


class GaitScheduler:
    """MATLAB get_Contact. Rows are FL, FR, RL, RR. Column 0 is now."""

    def __init__(self, mpc, gait):
        self.k = int(mpc["k"])
        self.dt = float(mpc["control_dt"])
        self.gait = int(gait["gait"])
        if not 1 <= self.gait <= len(GAIT_NAMES):
            raise ValueError(f"Unknown gait id {self.gait}. Expected 1 through {len(GAIT_NAMES)}.")
        self.name = GAIT_NAMES[self.gait - 1]
        stance = float(gait["t_stance"])
        swing = float(gait["t_swing"])
        if min(stance, swing) < self.dt or swing > (self.k - 1) * self.dt:
            raise ValueError("Each phase must span an MPC step and touchdown must fit the horizon.")
        half = (stance + swing) / 2
        offsets = np.array([
            [0, half, half, 0],                       # trot
            [0, 0, 0, 0],                             # pronk
            [0, 0, half, half],                       # bound
            [0, stance / 2, half, half + stance / 2], # gallop
            [0, half, 0, half],                       # pace
        ])[self.gait - 1]
        # MATLAB rounds to 0.1 ms. Use integer ticks so that 0.3 s wraps
        # exactly at a 0.1 + 0.2 s period, including after many cycles.
        self.stance = round(stance * 10000)
        self.period = round((stance + swing) * 10000)
        self.offsets = np.rint(offsets * 10000).astype(int)
        times = offsets[:, None] + np.arange(self.k) * self.dt
        self.ticks = np.rint(times * 10000).astype(int)

    def current_phase(self, current_time):
        """Scheduled contact and seconds until touchdown on the leg-control clock."""
        phase = (round(current_time * 10000) + self.offsets) % self.period
        return phase < self.stance, (self.period - phase) / 10000

    def predict(self, current_time):
        """Keep each MPC interval within one contact phase, including off-grid events."""
        phase = (round(current_time * 10000) + self.offsets) % self.period
        contact = np.empty((4, self.k), dtype=bool)
        intervals = np.empty(self.k)
        max_ticks = round(self.dt * 10000)
        for j in range(self.k):
            support = phase < self.stance
            contact[:, j] = support
            remaining = np.where(support, self.stance, self.period) - phase
            ticks = min(max_ticks, remaining.min())
            intervals[j] = ticks / 10000
            phase = (phase + ticks) % self.period
        return contact, intervals

    def get_contact(self, current_time):
        phase = (round(current_time * 10000) + self.ticks) % self.period
        return phase < self.stance
