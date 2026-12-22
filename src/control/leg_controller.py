import numpy as np

from control.stance_leg_controller import StanceLegController
from control.swing_leg_controller import SwingLegController


class LegController:
    """Dispatch the first MPC interval to the four torque-controlled legs."""

    def __init__(self, robot, gait, control_dt, foot_radii):
        self.stance = StanceLegController(robot["stance_controller"])
        self.swing = SwingLegController(robot["swing_controller"], gait["swing_height"])
        self.dt = control_dt
        self.foot_radii = foot_radii
        self.contact = np.ones(4, dtype=bool)
        self.forces = np.zeros((4, 3))

    def update_plan(self, state, contact, reference, lever_arms, forces):
        contact = np.asarray(contact, dtype=bool)
        for leg in np.flatnonzero(~contact[:, 0]):
            # get_R places the foot at the end of the last swing interval.
            touchdown = np.flatnonzero(contact[leg])[0]
            goal = reference[3:6, touchdown - 1] + lever_arms[touchdown - 1, leg]
            goal[2] += self.foot_radii[leg]
            if self.contact[leg]:
                self.swing.begin(state, leg, touchdown * self.dt, goal[2])
            self.swing.target[leg] = goal
        self.contact = contact[:, 0].copy()
        self.forces = forces

    def compute_torque(self, state):
        tau = np.empty((4, 3))
        # On early touchdown, stop tracking the descending trajectory. The
        # current plan keeps that leg unloaded until its scheduled stance.
        descending = state["time"] - self.swing.liftoff >= self.swing.duration / 2
        support = self.contact | (descending & state["foot_contacts"])
        for leg in range(4):
            if support[leg]:
                tau[leg] = self.stance.compute_torque(state, leg, self.forces[leg])
            else:
                tau[leg] = self.swing.compute_torque(state, leg)
        return tau
