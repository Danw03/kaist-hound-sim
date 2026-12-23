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
        
        self.mass = float(model.body_subtreemass[self.base_id])
        self.floor_id = model.geom("floor").id
        self.ground_z = float(model.geom_pos[self.floor_id, 2])
        self.foot_geoms = model.body_geomadr[self.foot_ids]
        self.foot_radii = model.geom_size[self.foot_geoms, 0]
        self.leg_for_geom = {geom: leg for leg, geom in enumerate(self.foot_geoms)}
        self.hip_ids = [model.body(f"{leg}_thigh").id for leg in ("FL", "FR", "RL", "RR")]
        self.inverse_inertia = None
        self.mass_matrix = np.empty((model.nv, model.nv))
        # Eq. (2) uses leg dynamics relative to the trunk. Keep its pose and
        # gravity orientation, but freeze its velocity in this scratch state.
        self.leg_data = mujoco.MjData(model)
        self.leg_bias = np.empty(model.nv)

    def calibrate(self, data):
        """Freeze the composite inertia about whole-body COM in trunk axes at reset."""
        com = data.subtree_com[self.base_id]
        rotation = data.xmat[self.base_id].reshape(3, 3)
        inertia = np.zeros((3, 3))
        for body in np.flatnonzero(self.model.body_rootid == self.base_id):
            axes = data.ximat[body].reshape(3, 3)
            offset = data.xipos[body] - com
            inertia += axes @ np.diag(self.model.body_inertia[body]) @ axes.T
            inertia += self.model.body_mass[body] * (
                np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset)
            )
        body_inertia = rotation.T @ inertia @ rotation
        self.inverse_inertia = np.linalg.inv(body_inertia)
        return {
            "mass": self.mass,
            "body_inertia": body_inertia,
            "hip_offsets": (data.xpos[self.hip_ids] - com) @ rotation,
        }

    def floor_contacts(self, data):
        for index, contact in enumerate(data.contact):
            if contact.efc_address < 0 or self.floor_id not in contact.geom:
                continue
            foot = contact.geom2 if contact.geom1 == self.floor_id else contact.geom1
            if foot in self.leg_for_geom:
                yield self.leg_for_geom[foot], index

    def measured_forces(self, data):
        """Call after mj_step2, when the contact forces have been resolved."""
        forces = np.zeros((4, 3))
        wrench = np.empty(6)
        for leg, index in self.floor_contacts(data):
            mujoco.mj_contactForce(self.model, data, index, wrench)
            contact = data.contact[index]
            sign = 1 if contact.geom1 == self.floor_id else -1
            forces[leg] += sign * contact.frame.reshape(3, 3).T @ wrench[:3]
        return forces

    def update(self, data):
        if self.inverse_inertia is None:
            self.calibrate(data)
        rotation = data.xmat[self.base_id].reshape(3, 3).copy()
        rpy = rotation_to_rpy(rotation)

        trunk_position = data.xpos[self.base_id].copy()
        trunk_com_position = data.xipos[self.base_id].copy()

        # Entire robot COM
        whole_body_com = data.subtree_com[self.base_id].copy()

        # MuJoCo does not necessarily calculate this unless requested
        mujoco.mj_subtreeVel(self.model, data)
        whole_body_com_velocity = data.subtree_linvel[self.base_id].copy()
        # The SRB represents the angular momentum of the trunk AND the legs.
        momentum = data.subtree_angmom[self.base_id]
        angular_velocity = rotation @ self.inverse_inertia @ rotation.T @ momentum
        mujoco.mj_fullM(self.model, data, self.mass_matrix)
        leg_inertia = self.mass_matrix[self.qvel_ids[:, :, None], self.qvel_ids[:, None, :]]

        fixed = self.leg_data
        fixed.qpos[:] = data.qpos
        fixed.qvel[6:] = data.qvel[6:]
        mujoco.mj_kinematics(self.model, fixed)
        mujoco.mj_comPos(self.model, fixed)
        mujoco.mj_comVel(self.model, fixed)
        mujoco.mj_rne(self.model, fixed, 0, self.leg_bias)

        body_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.base_id,
            body_velocity,
            0,
        )

        trunk_com_velocity = body_velocity[3:6].copy()

        foot_positions = data.xpos[self.foot_ids].copy()
        contact_points = foot_positions.copy()
        contact_points[:, 2] = self.ground_z
        contacts = np.zeros(4, dtype=bool)
        for leg, index in self.floor_contacts(data):
            contacts[leg] = True
            contact_points[leg] = data.contact[index].pos

        foot_velocities = np.zeros((4, 3))
        foot_jacobians = np.zeros((4, 3, 3))
        contact_jacobians = np.zeros((4, 3, 3))
        jdot_dq = np.empty((4, 3))
        jacobian_full = np.zeros((3, self.model.nv))

        for leg, foot_id in enumerate(self.foot_ids):
            # Swing targets the sphere center. Stance applies force at the ground.
            mujoco.mj_jacBody(self.model, data, jacobian_full, None, foot_id)
            foot_velocities[leg] = jacobian_full @ data.qvel
            foot_jacobians[leg] = jacobian_full[:, self.qvel_ids[leg]]
            mujoco.mj_jacDot(self.model, fixed, jacobian_full, None, foot_positions[leg], foot_id)
            jdot_dq[leg] = rotation.T @ (jacobian_full @ fixed.qvel)
            mujoco.mj_jac(self.model, data, jacobian_full, None, contact_points[leg], foot_id)
            contact_jacobians[leg] = jacobian_full[:, self.qvel_ids[leg]]

        return {
            "time": float(data.time),

            "rpy": rpy,
            "rotation": rotation,

            # MPC SRB translational state
            "position": whole_body_com,
            "linear_velocity": whole_body_com_velocity,

            "angular_velocity": angular_velocity,
            "trunk_angular_velocity": body_velocity[:3].copy(),

            "q": data.qpos[self.qpos_ids].copy(),
            "dq": data.qvel[self.qvel_ids].copy(),
            "leg_bias": self.leg_bias[self.qvel_ids],
            "leg_inertia": leg_inertia,
            "jdot_dq_body": jdot_dq,

            # Floating joint: world translation, body angular velocity.
            "base_velocity": data.qvel[:6].copy(),
            "trunk_position": trunk_position,
            "trunk_com_position": trunk_com_position,
            "trunk_com_velocity": trunk_com_velocity,
            "whole_body_com_position": whole_body_com,

            "foot_positions_world": foot_positions,
            "foot_velocities_world": foot_velocities,
            "foot_jacobians_world": foot_jacobians,
            "contact_jacobians_world": contact_jacobians,
            "foot_contacts": contacts,
        }
