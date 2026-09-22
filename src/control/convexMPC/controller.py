from control.mpc_controller import MPCController

class ConvexMPCController(MPCController):

    def __init__(self, mpc, robot, gravity):
        pass

    def compute_forces(self, state, Xref, contact_sequence):
        pass

    def get_current_state(self, state):
        pass

    def get_lever_arms(self, state, Xref):
        pass

    def get_a(self, Xref):
        pass

    def get_b(self, Xref, lever_arms, horizon_idx, contact_sequence):
        pass

    def get_qp(self, Xc, Xref, lever_arms, contact_sequence):
        pass

    def get_constraints(self, contact_sequence):
        pass

    def solve(self, H, g, A_ineq, b_ineq, lb, ub):
        pass

    @staticmethod
    def expand_current_forces(Uopt, current_contact):
        pass

    @staticmethod
    def rotation_z(yaw):
        pass

    @staticmethod
    def skew_symmetric(vector):
        pass
