import numpy as np

from control.stance_leg_controller import StanceLegController


class LegController:
    """Apply foot PD to four legs in FL, FR, RL, RR order."""

    def __init__(self, config):
        self.stance_controller = StanceLegController(config["stance_controller"])

    def compute_torque(
        self, state, desired_foot_positions_world, desired_foot_velocities_world=None
    ):
        """Return (4, 3) torques; targets must be supplied explicitly.

        State foot positions/velocities are (4, 3), world-frame. Each (3, 3)
        foot Jacobian maps that leg's [roll, hip, knee] rates to world velocity.
        """
        positions = np.asarray(state["foot_positions_world"], dtype=float)
        velocities = np.asarray(state["foot_velocities_world"], dtype=float)
        jacobians = np.asarray(state["foot_jacobians_world"], dtype=float)
        desired_positions = np.asarray(desired_foot_positions_world, dtype=float)
        desired_velocities = (
            np.zeros((4, 3)) if desired_foot_velocities_world is None
            else np.asarray(desired_foot_velocities_world, dtype=float)
        )
        if jacobians.shape != (4, 3, 3) or any(
            value.shape != (4, 3)
            for value in (positions, velocities, desired_positions, desired_velocities)
        ):
            raise ValueError("Expected (4, 3) foot arrays and (4, 3, 3) Jacobians.")

        return np.stack([
            self.stance_controller.compute_torque(
                foot_jacobian_world=jacobians[leg],
                foot_position_world=positions[leg],
                foot_velocity_world=velocities[leg],
                desired_foot_position_world=desired_positions[leg],
                desired_foot_velocity_world=desired_velocities[leg],
            )
            for leg in range(4)
        ])
