class StanceLegController:
    """Di Carlo et al., Eq. (4), at the point of contact."""

    def compute_torque(self, state, leg, grf_world):
        world_to_body = state["rotation"].T
        jacobian = world_to_body @ state["contact_jacobians_world"][leg]
        # MPC returns ground-on-foot GRF. The actuator commands foot-on-ground.
        force_body = world_to_body @ (-grf_world)
        return jacobian.T @ force_body
