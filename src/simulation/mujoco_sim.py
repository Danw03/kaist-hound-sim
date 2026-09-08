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
        self._camera_target_id = self.model.body("trunk").id
        self._camera_lookat_z = None

        self._step_prepared = False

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

        for leg in range(4):
            lower = self.torque_limits[leg, :, 0]
            upper = self.torque_limits[leg, :, 1]
            
            self.data.ctrl[self.actuator_ids[leg]] = np.clip(tau[leg], lower, upper)
        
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
            self.viewer.close()
            self.viewer = None
