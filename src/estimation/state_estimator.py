import mujoco
import numpy as np

from utils.rotation import rotation_to_rpy


class StateEstimator:
    """Read body and foot kinematics from MuJoCo in world coordinates."""

    def __init__(self, model):
        self.model = model
        
        self.qpos_ids = np.array([
            [16, 17, 18],   # FL (roll, hip, knee)
            [13, 14, 15],   # FR (roll, hip, knee)
            [10, 11, 12],   # RL (roll, hip, knee)
            [ 7,  8,  9],   # RR (roll, hip, knee)
        ], dtype=int)
        
        self.qvel_ids = np.array([
            [15, 16, 17],   # FL (roll, hip, knee)
            [12, 13, 14],   # FR (roll, hip, knee)
            [ 9, 10, 11],   # RL (roll, hip, knee)
            [ 6,  7,  8],   # RR (roll, hip, knee)
        ], dtype=int)
        
        self.base_id = model.body("trunk").id
        self.foot_ids = [
            model.body("FL_foot").id,
            model.body("FR_foot").id,
            model.body("RL_foot").id,
            model.body("RR_foot").id,
        ]
        
        self.mass = float(model.body_mass[self.base_id])

    def update(self, data):
        rotation = data.xmat[self.base_id].reshape(3, 3).copy()
        rpy = rotation_to_rpy(rotation)

        trunk_position = data.xpos[self.base_id].copy()
        trunk_com_position = data.xipos[self.base_id].copy()

        # Entire robot COM
        whole_body_com = data.subtree_com[self.base_id].copy()

        # MuJoCo does not necessarily calculate this unless requested
        mujoco.mj_subtreeVel(self.model, data)
        whole_body_com_velocity = data.subtree_linvel[self.base_id].copy()

        body_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.base_id,
            body_velocity,
            0,
        )

        angular_velocity = body_velocity[0:3].copy()
        trunk_com_velocity = body_velocity[3:6].copy()

        foot_positions = np.zeros((4, 3))
        foot_velocities = np.zeros((4, 3))
        foot_jacobians = np.zeros((4, 3, 3))
        jacobian_full = np.zeros((3, self.model.nv))
        foot_velocity = np.zeros(6)

        for leg in range(4):
            foot_id = self.foot_ids[leg]
            foot_positions[leg] = data.xpos[foot_id]

            # mj_objectVelocity returns [angular, linear] velocity.
            # The last argument 0 requests world-coordinate components.
            foot_velocity.fill(0.0)
            mujoco.mj_objectVelocity(
                self.model,
                data,
                mujoco.mjtObj.mjOBJ_BODY,
                foot_id,
                foot_velocity,
                0,
            )
            foot_velocities[leg] = foot_velocity[3:6]

            mujoco.mj_jacBody(
                self.model,
                data,
                jacobian_full,
                None,
                foot_id,
            )
            foot_jacobians[leg] = jacobian_full[:, self.qvel_ids[leg]]

        return {
            "time": float(data.time),

            "rpy": rpy,
            "rotation": rotation,

            # MPC SRB translational state
            "position": whole_body_com,
            "linear_velocity": whole_body_com_velocity,

            # Keep trunk rotational state
            "angular_velocity": angular_velocity,

            "q": data.qpos[self.qpos_ids].copy(),
            "dq": data.qvel[self.qvel_ids].copy(),

            # Debug / other controllers
            "trunk_position": trunk_position,
            "trunk_com_position": trunk_com_position,
            "trunk_com_velocity": trunk_com_velocity,
            "whole_body_com_position": whole_body_com,

            "foot_positions_world": foot_positions,
            "foot_velocities_world": foot_velocities,
            "foot_jacobians_world": foot_jacobians,
        }
