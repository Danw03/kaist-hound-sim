import numpy as np

from control.stance_leg_controller import StanceLegController
from control.swing_leg_controller import SwingLegController


class LegController:
    """Dispatch the first MPC interval to the four torque-controlled legs."""

    def __init__(self, robot, gait, foot_radii, ground_z):
        self.stance = StanceLegController()
        self.swing = SwingLegController(robot["swing_controller"], gait["swing_height"])
        self.ground_centers = ground_z + foot_radii
        self.scheduled = np.ones(4, dtype=bool)
        self.airborne = np.zeros(4, dtype=bool)
        self.contact = np.ones(4, dtype=bool)
        self.forces = np.zeros((4, 3))

    def update_contacts(self, state, scheduled, remaining):
        """Lift on schedule. After separation, switch on actual touchdown."""
        liftoff = self.scheduled & ~scheduled
        self.scheduled = scheduled
        for leg in np.flatnonzero(liftoff):
            self.swing.begin(state, leg, remaining[leg], self.ground_centers[leg])
        # A loaded foot can still touch the floor at the start of liftoff.
        self.airborne[liftoff] = False
        self.airborne |= ~state["foot_contacts"]
        touchdown = ~self.contact & (self.airborne | scheduled) & state["foot_contacts"]
        self.contact[liftoff] = False
        self.contact[touchdown] = True
        return bool(liftoff.any() or touchdown.any())

    def contact_plan(self, scheduled_plan):
        """Reconcile the current MPC interval with early and late landings."""
        plan = scheduled_plan.copy()
        early = self.contact & ~self.scheduled
        if early.any():
            # Load the newly landed leg until the next scheduled liftoff.
            plan[early] |= np.logical_and.accumulate(~plan[early], axis=1)
        plan[:, 0] = self.contact
        return plan

    def update_plan(self, contact, reference, lever_arms, forces):
        for leg in np.flatnonzero(~self.contact & ~self.scheduled):
            # At touchdown the first support arm starts at the preceding
            # reference endpoint, which is the predicted CoM at landing.
            landings = np.flatnonzero(contact[leg])
            if not len(landings):
                raise ValueError("Increase the MPC horizon k to include the next touchdown.")
            touchdown = landings[0]
            goal = reference[3:6, touchdown - 1] + lever_arms[touchdown, leg]
            goal[2] = self.ground_centers[leg] - self.swing.touchdown_depth
            self.swing.target[leg] = goal
        self.forces = forces

    def compute_torque(self, state):
        tau = np.empty((4, 3))
        for leg in range(4):
            if self.contact[leg]:
                tau[leg] = self.stance.compute_torque(state, leg, self.forces[leg])
            else:
                tau[leg] = self.swing.compute_torque(state, leg)
        return tau
