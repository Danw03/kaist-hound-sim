"""Foot-PD experiment. No MPC, gait scheduler, or SRB force allocation."""
import argparse
from pathlib import Path

import numpy as np
import yaml

from control.leg_controller import LegController
from estimation.state_estimator import StateEstimator
from simulation.mujoco_sim import MujocoSim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, help="Simulation duration in seconds.")
    args = parser.parse_args()
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    duration = args.duration if args.duration is not None else (10.0 if args.headless else np.inf)

    project_dir = Path(__file__).resolve().parents[1]
    with (project_dir / "config/simulation.yaml").open(encoding="utf-8") as file:
        sim_config = yaml.safe_load(file)
    with (project_dir / "config/robot.yaml").open(encoding="utf-8") as file:
        robot_config = yaml.safe_load(file)

    sim = MujocoSim(project_dir / sim_config["world"], sim_config)
    sim.reset(
        base_position=[0.0, 0.0, 0.583879],
        base_quaternion=[1.0, 0.0, 0.0, 0.0],
        joint_angles=np.tile([0.0, 0.65, -1.3], (4, 1)),
    )
    estimator = StateEstimator(sim.model)
    controller = LegController(robot_config)
    initial = estimator.update(sim.data)

    # Hold the initial foot offsets relative to the trunk COM. The target moves
    # with the trunk; freezing a foot target in world coordinates cannot by
    # itself hold the leg's posture when the floating base falls.
    offsets_body = (
        initial["foot_positions_world"] - initial["trunk_com_position"]
    ) @ initial["rotation"]
    next_report = 0.0

    try:
        if not args.headless:
            sim.open_viewer()
        while sim.data.time < duration and (args.headless or sim.is_running()):
            sim.prepare_step()
            state = estimator.update(sim.data)
            offsets_world = offsets_body @ state["rotation"].T
            desired_positions = state["trunk_com_position"] + offsets_world
            desired_velocities = state["trunk_com_velocity"] + np.cross(
                state["angular_velocity"], offsets_world
            )
            tau = controller.compute_torque(state, desired_positions, desired_velocities)
            sim.step(tau)
            if state["time"] >= next_report:
                error = np.linalg.norm(desired_positions - state["foot_positions_world"], axis=1)
                print(
                    f't={state["time"]:.2f}s '
                    f'trunk_z={state["trunk_com_position"][2]:.3f}m '
                    f'foot_error_max={error.max():.4f}m '
                    f'torque_max={np.abs(tau).max():.2f}Nm',
                    flush=True,
                )
                next_report += 1.0
            sim.render()
    finally:
        sim.close()


if __name__ == "__main__":
    main()
