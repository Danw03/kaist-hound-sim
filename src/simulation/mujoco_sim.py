import time

import mujoco
import mujoco.viewer
import numpy as np


class MujocoSim:
    def __init__(self, world_path, config):
        self.model = mujoco.MjModel.from_xml_path(str(world_path))

        self.dt = float(config["timestep"])

        self.model.opt.timestep = self.dt
        self.model.opt.gravity[:] = config["gravity"]
        self.model.opt.noslip_iterations = config.get("noslip_iterations", 0)
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

        self.data = mujoco.MjData(self.model)

        self.actuator_ids = np.array([
            [ 0,  1,  2],   # FL (roll, hip, knee)
            [ 3,  4,  5],   # FR (roll, hip, knee)
            [ 6,  7,  8],   # RL (roll, hip, knee)
            [ 9, 10, 11],   # RR (roll, hip, knee)
        ], dtype=int)

        self.torque_limits = self.model.actuator_ctrlrange[self.actuator_ids]

        self.viewer = None
        self.viewer_options = config["viewer"]
        self._camera_target_id = self.model.body("trunk").id
        self._camera_lookat_z = None

        self._step_prepared = False

    def reset_on_ground(self, joint_angles, estimator):
        """Set the floating-base height from the lowest point of the four spheres."""
        self.reset([0, 0, 0.6], [1, 0, 0, 0], np.tile(joint_angles, (4, 1)))
        soles = self.data.xpos[estimator.foot_ids, 2] - estimator.foot_radii
        # Seed the compliant contact solver with 1 mm of compression.
        self.data.qpos[2] += estimator.ground_z - 0.001 - soles.min()
        mujoco.mj_forward(self.model, self.data)
        if len(set(leg for leg, _ in estimator.floor_contacts(self.data))) != 4:
            raise ValueError("Initial pose must put all four feet on the floor.")

    def apply_disturbance(self, force, offset):
        """External world force at a world-frame offset from the robot COM."""
        trunk = self._camera_target_id
        lever = self.data.subtree_com[trunk] + offset - self.data.xipos[trunk]
        self.data.xfrc_applied[trunk, :3] = force
        self.data.xfrc_applied[trunk, 3:] = np.cross(lever, force)

    def reset(self, base_position, base_quaternion, joint_angles):
        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[0:3] = base_position
        self.data.qpos[3:7] = base_quaternion
        
        self.data.qpos[16:19] = joint_angles[0]  # FL (roll, hip, knee)
        self.data.qpos[13:16] = joint_angles[1]  # FR (roll, hip, knee)
        self.data.qpos[10:13] = joint_angles[2]  # RL (roll, hip, knee)
        self.data.qpos[7:10] = joint_angles[3]   # RR (roll, hip, knee)

        mujoco.mj_forward(self.model, self.data)

        self._step_prepared = False

        self._wall_start = time.perf_counter()
        self._sim_start = float(self.data.time)
        self._next_render = float(self.data.time)

    def prepare_step(self):
        if self._step_prepared:
            raise RuntimeError("Current step is already prepared.")
        
        mujoco.mj_step1(self.model, self.data)
        self._step_prepared = True

    def step(self, tau):
        if not self._step_prepared:
            raise RuntimeError("Call prepare_step() before each step().")

        tau = np.asarray(tau, dtype=float)

        if tau.shape != (4, 3) or not np.isfinite(tau).all():
            raise ValueError("Motor torques must be a finite (4, 3) array.")
        self.data.ctrl[self.actuator_ids] = np.clip(
            tau, self.torque_limits[..., 0], self.torque_limits[..., 1]
        )
        
        mujoco.mj_step2(self.model, self.data)
        
        self._step_prepared = False

    def open_viewer(self):
        self.viewer = mujoco.viewer.launch_passive(
            self.model, self.data
        )
        
        self._camera_lookat_z = float(
            self.data.xpos[self._camera_target_id, 2]
        )

        with self.viewer.lock():
            # Set the initial values once so the viewer's hotkeys keep working.
            flags = self.viewer.opt.flags
            flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = self.viewer_options["contact_forces"]
            flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = self.viewer_options["perturb_forces"]
            flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = self.viewer_options["contact_points"]
            flags[mujoco.mjtVisFlag.mjVIS_CONTACTSPLIT] = self.viewer_options["split_contact_forces"]
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.viewer.cam.lookat[:] = [
                self.data.xpos[self._camera_target_id, 0],
                self.data.xpos[self._camera_target_id, 1],
                self._camera_lookat_z,
            ]
            self.viewer.cam.distance = 2.5
            self.viewer.cam.azimuth = 135.0
            self.viewer.cam.elevation = -20.0

        self._step_prepared = False

        self._wall_start = time.perf_counter()
        self._sim_start = float(self.data.time)
        self._next_render = float(self.data.time)

    def is_running(self):
        return self.viewer is not None and self.viewer.is_running()
    
    def render(self):
        if self.viewer is None or self.data.time < self._next_render:
            return

        with self.viewer.lock():
            self.viewer.cam.lookat[0] = self.data.xpos[
                self._camera_target_id, 0
            ]
            self.viewer.cam.lookat[1] = self.data.xpos[
                self._camera_target_id, 1
            ]
            self.viewer.cam.lookat[2] = self._camera_lookat_z

        self.viewer.sync()
        
        self._step_prepared = False
        self._next_render = float(self.data.time) + 1.0 / 60.0
        
        sim_elapsed = self.data.time - self._sim_start
        wall_elapsed = time.perf_counter() - self._wall_start
        delay = sim_elapsed - wall_elapsed

        if delay > 0:
            time.sleep(delay)

    def close(self):
        if self.viewer is not None:
            # close() requests shutdown. Let the passive render thread release
            # its model before Python terminates GLFW on Windows.
            try:
                self.viewer.close()
                deadline = time.monotonic() + 2.0
                while self.viewer.m is not None and time.monotonic() < deadline:
                    time.sleep(0.01)
            except mujoco.UnexpectedError:
                # The user closed the window and the native viewer is already gone.
                pass
            finally:
                self.viewer = None
