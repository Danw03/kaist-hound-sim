"""KAIST Hound ConvexMPC with a MuJoCo plant and joint torque control."""

import argparse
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
from planning.gait_scheduler import GAIT_NAMES, GaitScheduler
from planning.reference_generator import ReferenceGenerator
from simulation.history import History
from simulation.mujoco_sim import MujocoSim


def read_config(name):
    path = Path(__file__).resolve().parents[1] / "config" / f"{name}.yaml"
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, help="Override config/simulation.yaml duration in seconds.")
    parser.add_argument("--gait", choices=GAIT_NAMES, help="Defaults to config/gait.yaml.")
    parser.add_argument("--vx", type=float, help="Forward velocity in m/s.")
    parser.add_argument("--vy", type=float, help="Lateral velocity in m/s.")
    parser.add_argument("--yaw-rate", type=float, help="Yaw rate in deg/s.")
    parser.add_argument("--push", type=float, nargs=3, metavar=("FX", "FY", "FZ"),
                        help="World force in N during the configured disturbance interval.")
    parser.add_argument("--log", type=Path, help="Save the simulation and MPC histories to .npz.")
    parser.add_argument("--results-dir", type=Path, help="Save MATLAB plots here instead of a dated results folder.")
    parser.add_argument("--plot", type=Path, help="Also export a measured vs. MPC force summary, e.g. trot.png.")
    args = parser.parse_args()
    commands = [value for value in (args.vx, args.vy, args.yaw_rate) if value is not None]
    if not np.isfinite(commands + (args.push or [])).all():
        parser.error("Velocity and force commands must be finite.")
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    return args


def run(args):
    project_dir = Path(__file__).resolve().parents[1]
    simulation = read_config("simulation")
    duration = args.duration if args.duration is not None else float(simulation["duration"])
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Simulation duration must be finite and positive.")
    robot = read_config("robot")
    mpc = read_config("mpc")
    gait = read_config("gait")
    if args.gait is not None:
        gait["gait"] = GAIT_NAMES.index(args.gait) + 1
    if args.vx is not None:
        gait["v_des"][0] = args.vx
    if args.vy is not None:
        gait["v_des"][1] = args.vy
    if args.yaw_rate is not None:
        gait["w_des"] = args.yaw_rate

    disturbance = simulation["disturbance"]
    push = np.asarray(args.push if args.push is not None else disturbance["force"])
    start, end = disturbance["time"]
    scheduler = GaitScheduler(mpc, gait)
    sim = MujocoSim(project_dir / simulation["world"], simulation)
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
    history = History(record_details=args.log is not None or args.plot is not None)
    gait_name = scheduler.name
    results = simulation["results"]
    directory = args.results_dir
    if directory is None:
        run_name = f"{datetime.now():%Y%m%d_%H%M%S_%f}_{gait_name}"
        directory = project_dir / results["directory"] / run_name
    print(f"gait={gait_name} duration={duration:g}s mass={estimator.mass:.3f}kg "
          f"dt={sim.dt:g}s max_MPC_dt={mpc['control_dt']:g}s horizon={controller.k}", flush=True)
    step = 0
    next_mpc = 0
    next_report = 0.0
    show_plots = False
    try:
        if not args.headless:
            sim.open_viewer()
            print("Viewer keys  F contact forces | B external forces | C contact points | P split forces")
        while step * sim.dt < duration and (args.headless or sim.is_running()):
            sim.prepare_step()
            state = estimator.update(sim.data)
            changed = legs.update_contacts(state, *scheduler.current_phase(state["time"]))
            if changed or step >= next_mpc:
                scheduled, intervals = scheduler.predict(state["time"])
                # Apply only the first interval, even when it ends before control_dt.
                next_mpc = step + max(1, round(intervals[0] / sim.dt))
                reference = reference_generator.generate_reference(state, intervals)
                contact = legs.contact_plan(scheduled)
                arms = planner.get_lever_arms(state, reference, contact)
                before = perf_counter()
                forces = controller.compute_forces(state, reference, contact, arms, intervals)
                elapsed = perf_counter() - before
                legs.update_plan(contact, reference, arms, forces)
                history.plan(state, controller, elapsed, reference, contact, arms, intervals)

            if push.any():
                applied = push if start <= step * sim.dt < end else np.zeros(3)
                sim.apply_disturbance(applied, disturbance["offset"])
            tau = legs.compute_torque(state)
            sim.step(tau)
            measured = estimator.measured_forces(sim.data)
            history.step(state, controller, measured, tau, sim.data.ctrl[sim.actuator_ids])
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
        show_plots = results["show_plots"] and not args.headless
    finally:
        sim.close()
        # On interruption keep the completed steps without blocking in a plot window.
        if step:
            history.report()
            if args.log is not None:
                history.save(args.log)
            if args.plot is not None:
                history.plot(args.plot, gait_name)
            history.plot_results(directory, gait_name, step * sim.dt, show=show_plots)


if __name__ == "__main__":
    run(parse_args())
