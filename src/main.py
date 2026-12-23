"""KAIST Hound ConvexMPC with a MuJoCo plant and joint torque control."""

import os
from datetime import datetime
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    # The small dense QPs run faster without BLAS thread dispatch each tick.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import yaml

from control.convexMPC.controller import ConvexMPCController
from control.leg_controller import LegController
from estimation.state_estimator import StateEstimator
from planning.footstep_planner import FootstepPlanner
from planning.gait_scheduler import GaitScheduler
from planning.reference_generator import ReferenceGenerator
from simulation.history import History
from simulation.mujoco_sim import MujocoSim


ROOT = Path(__file__).resolve().parents[1]


def read_config(name):
    path = ROOT / "config" / f"{name}.yaml"
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def run():
    simulation = read_config("simulation")
    duration = float(simulation["duration"])
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Simulation duration must be finite and positive.")
    robot = read_config("robot")
    mpc = read_config("mpc")
    gait = read_config("gait")
    disturbance = simulation["disturbance"]
    push = np.asarray(disturbance["force"], dtype=float)
    start, end = disturbance["time"]
    if not np.isfinite([*gait["v_des"], gait["w_des"], *push]).all():
        raise ValueError("Velocity and force commands must be finite.")
    scheduler = GaitScheduler(mpc, gait)
    sim = MujocoSim(ROOT / simulation["world"], simulation)
    steps_per_mpc = round(mpc["control_dt"] / sim.dt)
    if steps_per_mpc < 1 or not np.isclose(steps_per_mpc * sim.dt, mpc["control_dt"]):
        raise ValueError("MPC interval must be a positive multiple of simulation timestep.")

    estimator = StateEstimator(sim.model)
    sim.reset_on_ground(robot["joint_angles"], estimator)
    nominal = estimator.calibrate(sim.data)
    gravity = float(sim.model.opt.gravity[2])
    reference_generator = ReferenceGenerator(mpc, gait, gravity)
    planner = FootstepPlanner(nominal["hip_offsets"], gait["t_stance"], estimator.ground_z)
    controller = ConvexMPCController(mpc, nominal, gravity)
    legs = LegController(robot, gait, estimator.foot_radii, estimator.ground_z)
    history = History(legs.ground_centers, gait["t_stance"] + gait["t_swing"])
    results = simulation["results"]
    directory = ROOT / results["directory"] / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{scheduler.name}"
    print(f"gait={scheduler.name} duration={duration:g}s mass={estimator.mass:.3f}kg "
          f"dt={sim.dt:g}s max_MPC_dt={mpc['control_dt']:g}s horizon={controller.k}", flush=True)
    step = 0
    next_mpc = 0
    next_report = 0.0
    has_push = push.any()
    no_force = np.zeros(3)
    show_plots = False
    try:
        if simulation["viewer"]["enabled"]:
            sim.open_viewer()
            print("Viewer keys  F contact forces | B external forces | C contact points | P split forces")
        while step * sim.dt < duration and sim.is_running():
            sim.prepare_step()
            state = estimator.update(sim.data)
            changed = legs.update_contacts(state, *scheduler.current_phase(state["time"]))
            if changed or step >= next_mpc:
                scheduled, intervals = scheduler.predict(state["time"], through_touchdown=True)
                # Apply only the first interval, even when it ends before control_dt.
                next_mpc = step + max(1, round(intervals[0] / sim.dt))
                reference = reference_generator.generate_reference(state, intervals)
                contact = legs.contact_plan(scheduled)
                arms = planner.get_lever_arms(state, reference, contact)
                # Only foot placement needs to see beyond the MPC horizon.
                k = controller.k
                before = perf_counter()
                forces = controller.compute_forces(state, reference[:, :k], contact[:, :k], arms[:k], intervals[:k])
                elapsed = perf_counter() - before
                legs.update_plan(contact, reference, arms, forces)
                history.plan(state, controller, elapsed, reference[:, :k], contact[:, :k], arms[:k], intervals[:k])

            if has_push:
                applied = push if start <= step * sim.dt < end else no_force
                sim.apply_disturbance(applied, disturbance["offset"])
            tau = legs.compute_torque(state)
            sim.step(tau)
            measured = estimator.measured_forces(sim.data)
            history.step(state, controller, legs, measured, tau, sim.data.ctrl[sim.actuator_ids])
            if step * sim.dt >= next_report:
                print(
                    f't={state["time"]:.2f}s com={state["position"].round(4)}m '
                    f'v={state["linear_velocity"].round(3)}m/s '
                    f'rpy={np.rad2deg(state["rpy"]).round(2)}deg '
                    f'contacts={state["foot_contacts"].sum()} '
                    f'Fz={measured[:, 2].sum():.1f}N', flush=True,
                )
                next_report += 1.0
            step += 1
            sim.render()
        show_plots = results["show_plots"]
    finally:
        sim.close()
        # On interruption keep the completed steps without blocking in a plot window.
        if step:
            history.save(directory, step * sim.dt, show_plots)


if __name__ == "__main__":
    run()
