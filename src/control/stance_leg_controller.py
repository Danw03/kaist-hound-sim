class StanceLegController:
    def compute_torque(self, foot_jacobian_world, ground_reaction_force_world):
        foot_force_world = -ground_reaction_force_world
        return foot_jacobian_world.T @ foot_force_world
