from pathlib import Path

import numpy as np
import yaml

from control.leg_controller import LegController
from estimation.state_estimator import StateEstimator
from simulation.mujoco_sim import MujocoSim


def main():
    project_dir = Path(__file__).resolve().parents[1]

    config_path = project_dir / "config" / "simulation.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        sim_config = yaml.safe_load(file)

    world_path = project_dir / sim_config["world"]

    sim = MujocoSim(world_path, sim_config)

    joint_angles = np.array([
        [0.0, 0.65, -1.3],  # FL (roll, hip, knee)
        [0.0, 0.65, -1.3],  # FR (roll, hip, knee)
        [0.0, 0.65, -1.3],  # RL (roll, hip, knee)
        [0.0, 0.65, -1.3],  # RR (roll, hip, knee)
    ])

    sim.reset(
        base_position=[0.0, 0.0, 0.58],
        base_quaternion=[1.0, 0.0, 0.0, 0.0],
        joint_angles=joint_angles,
    )

    state_estimator = StateEstimator(sim.model)
    state_estimator.reset(sim.data)
    leg_controller = LegController()

    # ConvexMPC를 연결하기 전 standing 테스트용 입력
    contact = np.ones(4, dtype=bool)
    forces_world = np.zeros((4, 3))
    forces_world[:, 2] = (
            95.94,   # FL
            95.84,   # FR
            114.99,  # RL
            114.89,  # RR
    )

    sim.open_viewer()
    step_count = 0

    try:
        while sim.is_running():
            sim.prepare_step()
            state = state_estimator.update(sim.data)

            if step_count == 0:
                print("Initial RPY:", state["rpy"])
                print("Initial SRB position:", state["position"])
                print("Joint angles:", state["q"])
            
            if step_count % 25 == 0:
                pass
            
            tau = leg_controller.compute_torque(
                state,
                contact,
                forces_world,
            )

            sim.step(tau)
            sim.render()
            step_count += 1

    finally:
        sim.close()


if __name__ == "__main__":
    main()
