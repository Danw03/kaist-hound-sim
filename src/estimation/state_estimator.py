import mujoco
import numpy as np

from utils.rotation import rotation_to_rpy


class StateEstimator:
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
        
        self.mass = float(model.body_subtreemass[self.base_id])
        self.com_offset_body = None

    def reset(self, data):
        rotation = data.xmat[self.base_id].reshape(3, 3)
        trunk_position = data.xpos[self.base_id]
        whole_body_com = data.subtree_com[self.base_id]

        self.com_offset_body = (rotation.T @ (whole_body_com - trunk_position)).copy()

    def update(self, data):
        if self.com_offset_body is None:
            raise RuntimeError("Call StateEstimator.reset() before update().")

        rotation = data.xmat[self.base_id].reshape(3, 3).copy()
        rpy = rotation_to_rpy(rotation)

        trunk_position = data.xpos[self.base_id].copy()
        com_offset_world = rotation @ self.com_offset_body
        srb_position = trunk_position + com_offset_world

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
        trunk_com_to_srb = srb_position - data.xipos[self.base_id]
        srb_velocity = (
            trunk_com_velocity
            + np.cross(angular_velocity, trunk_com_to_srb)
        )

        foot_positions = np.zeros((4, 3))
        foot_jacobians = np.zeros((4, 3, 3))
        jacobian_full = np.zeros((3, self.model.nv))

        for leg in range(4):
            foot_id = self.foot_ids[leg]
            foot_positions[leg] = data.xpos[foot_id]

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
            "position": srb_position,
            "angular_velocity": angular_velocity,
            "linear_velocity": srb_velocity,
            "q": data.qpos[self.qpos_ids].copy(),
            "dq": data.qvel[self.qvel_ids].copy(),
            "trunk_position": trunk_position,
            "foot_positions_world": foot_positions,
            "foot_jacobians_world": foot_jacobians,
        }
