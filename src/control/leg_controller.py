import numpy as np

from control.stance_leg_controller import StanceLegController


class LegController:
    def __init__(self):
        self.stance_controller = StanceLegController()

    def compute_torque(self, state, contact, forces_world):
        tau = np.zeros((4, 3))

        for leg in range(4):
            if contact[leg]:
                tau[leg] = self.stance_controller.compute_torque(state["foot_jacobians_world"][leg], forces_world[leg])

        return tau
