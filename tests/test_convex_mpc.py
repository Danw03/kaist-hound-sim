import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from control.convexMPC.controller import ConvexMPCController
from main import read_config, run
from planning.footstep_planner import FootstepPlanner
from planning.gait_scheduler import GAIT_NAMES, GaitScheduler
from planning.reference_generator import ReferenceGenerator
from simulation.history import History


class ConvexMPCTest(unittest.TestCase):
    def test_matlab_gait_ids_and_phase_offsets(self):
        mpc = read_config("mpc")
        # Contact pattern 75 ms into a 100 ms support, 200 ms swing cycle.
        patterns = {"trot": [1, 0, 0, 1], "pronk": [1, 1, 1, 1], "bound": [1, 1, 0, 0],
                    "gallop": [1, 0, 0, 0], "pace": [1, 0, 1, 0]}
        self.assertEqual(GAIT_NAMES, tuple(patterns))
        for index, (name, feet) in enumerate(patterns.items(), 1):
            with self.subTest(gait=name):
                scheduler = GaitScheduler(mpc, dict(gait=index, t_stance=.1, t_swing=.2))
                self.assertEqual(scheduler.name, name)
                np.testing.assert_array_equal(scheduler.current_phase(.075)[0], feet)
                plan, _ = scheduler.predict(.075)
                np.testing.assert_array_equal(plan[:, 0], feet)
                self.assertTrue(plan.any(axis=1).all())
                self.assertTrue((~plan).any(axis=1).all())
        for index in (0, 6):
            with self.assertRaisesRegex(ValueError, "Unknown gait id"):
                GaitScheduler(mpc, dict(gait=index, t_stance=.1, t_swing=.2))

    def test_zero_command_replans_from_measured_com(self):
        mpc = read_config("mpc")
        gait = dict(read_config("gait"), gait=1, v_des=[0., 0., 0.], w_des=0.)
        gen = ReferenceGenerator(mpc, gait, -9.81)
        state = dict(position=np.array([1.5, -2.5, .54]), rpy=np.zeros(3),
                     linear_velocity=np.zeros(3), angular_velocity=np.zeros(3))
        gen.generate_reference(state)
        state["position"] += [.1, -.2, .03]
        ref = gen.generate_reference(state)
        np.testing.assert_allclose(ref[3:6].T, np.tile([1.6, -2.7, .54], (mpc["k"], 1)))
        np.testing.assert_array_equal(ref[6:12], 0.)

    def test_trot_phase_boundaries_and_flight(self):
        scheduler = GaitScheduler(read_config("mpc"), dict(gait=1, t_stance=0.1, t_swing=0.2))
        cycle = scheduler.predict(0.0)[0][:, :12]
        np.testing.assert_array_equal(cycle.sum(axis=0), [2] * 4 + [0] * 2 + [2] * 4 + [0] * 2)
        np.testing.assert_array_equal(cycle[:, 0], [1, 0, 0, 1])
        np.testing.assert_array_equal(cycle[:, 6], [0, 1, 1, 0])
        for time in (0.3, 0.6, 3.0, 30.0):
            np.testing.assert_array_equal(scheduler.predict(time)[0][:, :12], cycle)

    def test_turn_with_changing_contacts(self):
        # MATLAB R2025a genRef, Eqs. (25), (33) with expm, then quadprog.
        mpc = read_config("mpc")
        gait = dict(gait=1, t_stance=0.1, t_swing=0.2, v_des=[1, 0, 0],
                    a_des=10, w_des=15, alpha_des=30)
        robot = dict(mass=43, body_inertia=np.diag([0.41, 2.1, 2.1]))
        hips = np.array([[0.365, 0.12, 0], [0.365, -0.12, 0],
                         [-0.365, 0.12, 0], [-0.365, -0.12, 0]])
        position = np.array([0.1, -0.1, 0.6])
        state = dict(rpy=np.array([0.02, -0.03, 0.3]), position=position,
                     angular_velocity=np.array([0.03, -0.04, 0.07]),
                     linear_velocity=np.array([0.3, 0.05, -0.02]),
                     foot_positions_world=position + hips - [0, 0, 0.6])
        controller = ConvexMPCController(mpc, robot, -9.8)
        reference = ReferenceGenerator(mpc, gait, -9.8).generate_reference(state)
        scheduler = GaitScheduler(mpc, gait)
        # The MATLAB reference fixture samples on a uniform time grid.
        times = .055 + np.arange(mpc["k"]) * mpc["control_dt"]
        contact = np.column_stack([scheduler.current_phase(t)[0] for t in times])
        arms = FootstepPlanner(hips, 0.1, 0).get_lever_arms(state, reference, contact)
        forces = controller.compute_forces(state, reference, contact, arms)
        np.testing.assert_allclose(reference[[2, 9, 10], 0], [0.3019136246, 0.5341094108, 0.1377085160])
        np.testing.assert_allclose(arms[0, 0], [.365, .12, -.6])
        np.testing.assert_allclose(arms[1, 0], state["foot_positions_world"][0] - reference[3:6, 0])
        np.testing.assert_allclose(forces[[0, 3]], [[6, -6, 10],
                                                  [292.635715, 84.901581, 598.783633]], atol=.002)
        self.assertAlmostEqual(controller.objective, -525.63326381, places=5)
        np.testing.assert_array_equal(controller.forces[~contact.T], 0)
        active = controller.forces[contact.T]
        self.assertTrue(np.all(np.abs(active[:, :2]) <= 0.6 * active[:, 2:] + 1e-5))
        self.assertTrue(np.all((active[:, 2] >= 10 - 1e-5) & (active[:, 2] <= 666 + 1e-5)))


class MuJoCoTest(unittest.TestCase):
    def simulate(self, speed, duration):
        sim = read_config("simulation")
        sim["duration"] = duration
        sim["viewer"]["enabled"] = False
        sim["results"]["show_plots"] = False
        sim["disturbance"]["force"] = [0., 0., 0.]
        gait = dict(read_config("gait"), gait=1, v_des=[speed, 0., 0.], w_des=0.)
        configs = dict(simulation=sim, gait=gait, mpc=read_config("mpc"), robot=read_config("robot"))
        with tempfile.TemporaryDirectory() as directory, patch("main.read_config", configs.__getitem__):
            sim["results"]["directory"] = directory
            run()
            folder, = Path(directory).iterdir()
            for filename in ("state_graphs.png", "force_graphs.png", "gait_graphs.png", "swing_graphs.png"):
                with Image.open(folder / filename) as image:
                    self.assertEqual(image.format, "PNG")
                    image.verify()
            with np.load(folder / "run.npz") as samples:
                return dict(samples)

    def test_configured_duration_and_viewer_forces(self):
        config = read_config("simulation")
        config["duration"] = 0.031
        config["viewer"].update(enabled=True, contact_forces=True, perturb_forces=True)
        with patch("main.read_config") as read, \
                patch("mujoco.viewer.launch_passive") as launch, \
                patch.object(History, "save", autospec=True) as plot:
            read.side_effect = lambda name: config if name == "simulation" else read_config(name)
            viewer = launch.return_value
            viewer.opt = mujoco.MjvOption()
            viewer.cam = mujoco.MjvCamera()
            viewer.m = None
            run()
            history = plot.call_args.args[0]
            self.assertEqual(len(history.samples["t"]), 31)
            self.assertEqual(len(history.samples["F"]), 2)
            self.assertTrue(viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE])
            self.assertTrue(viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE])

    def test_zero_speed_trot_keeps_cycling(self):
        data = self.simulate(speed=0., duration=1.)
        self.assertTrue(data["contact"].any(axis=0).all())
        self.assertTrue((~data["contact"]).any(axis=0).all())
        self.assertTrue((~data["foot_contacts"]).any(axis=0).all())
        self.assertGreater(data["X"][:, 5].min(), .45)
        np.testing.assert_array_equal(data["F"][~data["contact"]], 0.)

    def test_trot_tracks_speed_and_lifts_each_foot(self):
        data = self.simulate(speed=1., duration=2.)
        scheduler = GaitScheduler(read_config("mpc"), dict(read_config("gait"), gait=1))
        expected = [scheduler.current_phase(t)[0] for t in data["t"]]
        np.testing.assert_array_equal(data["scheduled_contact"], expected)
        support = data["contact"][np.searchsorted(data["t_mpc"], data["t"], side="right") - 1]
        self.assertTrue(np.isnan(data["swing_reference"][support]).all())
        self.assertTrue(np.isfinite(data["swing_reference"][~support]).all())
        # A contact event can advance the next MPC solve.
        intervals = np.diff(np.append(data["t_mpc"], 2.0))
        self.assertTrue(np.all(intervals > 0))
        self.assertLessEqual(intervals.max(), read_config("mpc")["control_dt"] + 1e-9)
        self.assertTrue(np.all(intervals <= data["mpc_intervals"][:, 0] + 1e-9))
        self.assertTrue(np.isfinite(data["X"]).all())
        self.assertTrue(np.all(data["foot_positions"][:, :, 2].max(axis=0) > 0.075))
        self.assertTrue(np.any(~data["foot_contacts"].any(axis=1)))
        np.testing.assert_array_equal(data["F"][~data["contact"]], 0)
        settled = data["X"][data["t"] >= 1.0]
        self.assertAlmostEqual(settled[:, 9].mean(), 1.0, delta=0.05)
        self.assertLess(np.abs(settled[:, :2]).max(), np.deg2rad(4))
