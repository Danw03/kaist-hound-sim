from pathlib import Path

import numpy as np
import yaml

from control.convexMPC.controller import ConvexMPCController
from control.leg_controller import LegController
from estimation.state_estimator import StateEstimator
from simulation.mujoco_sim import MujocoSim
from planning.gait_scheduler import GaitScheduler
from planning.reference_generator import ReferenceGenerator


def main():
    project_dir = Path(__file__).resolve().parents[1]
    config_dir = project_dir / "config"

    with (config_dir / "simulation.yaml").open("r", encoding="utf-8") as file:
        sim_config = yaml.safe_load(file)
    with (config_dir / "mpc.yaml").open("r", encoding="utf-8") as file:
        mpc_config = yaml.safe_load(file)
    with (config_dir / "gait.yaml").open("r", encoding="utf-8") as file:
        gait_config = yaml.safe_load(file)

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
    reference_generator = ReferenceGenerator(mpc_config, gait_config, sim.model.opt.gravity[2])
    gait_scheduler = GaitScheduler(mpc_config, gait_config)
    mpc_controller = ConvexMPCController(sim.model, mpc_config)

    mpc_steps = round(mpc_config["control_dt"] / sim_config["timestep"])
    contact_sequence = gait_scheduler.get_contact(sim.data.time)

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
            
            if step_count % mpc_steps == 0:
                Xref = reference_generator.generate_reference(state)
                contact_sequence = gait_scheduler.get_contact(state["time"])
                forces_world = mpc_controller.compute_forces(
                    state,
                    Xref,
                    contact_sequence,
                )

            current_contact = contact_sequence[:, 0]
            
            tau = leg_controller.compute_torque(
                state,
                current_contact,
                forces_world,
            )

            sim.step(tau)
            sim.render()
            step_count += 1

    finally:
        sim.close()


if __name__ == "__main__":
    main()
