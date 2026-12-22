import subprocess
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
from main import parse_args, read_config, run
from planning.footstep_planner import FootstepPlanner
from planning.gait_scheduler import GaitScheduler
from planning.reference_generator import ReferenceGenerator
from simulation.history import History


class ConvexMPCTest(unittest.TestCase):
    def test_trot_phase_boundaries_and_flight(self):
        scheduler = GaitScheduler(read_config("mpc"), dict(gait=1, t_stance=0.1, t_swing=0.2))
        cycle = scheduler.get_contact(0.0)[:, :12]
        np.testing.assert_array_equal(cycle.sum(axis=0), [2] * 4 + [0] * 2 + [2] * 4 + [0] * 2)
        np.testing.assert_array_equal(cycle[:, 0], [1, 0, 0, 1])
        np.testing.assert_array_equal(cycle[:, 6], [0, 1, 1, 0])
        for time in (0.3, 0.6, 3.0, 30.0):
            np.testing.assert_array_equal(scheduler.get_contact(time)[:, :12], cycle)

    def test_matlab_turn_with_changing_contacts(self):
        # Reference values from MATLAB R2025a genRef, get_R, get_QP and quadprog.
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
        contact = GaitScheduler(mpc, gait).get_contact(0.055)
        arms = FootstepPlanner(hips, 0.1, 0).get_lever_arms(state, reference, contact)
        forces = controller.compute_forces(state, reference, contact, arms)
        np.testing.assert_allclose(reference[[2, 9, 10], 0], [0.3019136246, 0.5341094108, 0.1377085160])
        np.testing.assert_allclose(arms[0, 1], [0.4109030709, 0.0024411171, -0.6])
        np.testing.assert_allclose(forces[[0, 3]], [[6, -5.925128, 10],
                                                  [286.821014, 82.501586, 584.304395]], atol=0.002)
        self.assertAlmostEqual(controller.objective, -485.277682586, places=5)
        np.testing.assert_array_equal(controller.forces[~contact.T], 0)
        active = controller.forces[contact.T]
        self.assertTrue(np.all(np.abs(active[:, :2]) <= 0.6 * active[:, 2:] + 1e-5))
        self.assertTrue(np.all((active[:, 2] >= 10 - 1e-5) & (active[:, 2] <= 666 + 1e-5)))


class MuJoCoTest(unittest.TestCase):
    def simulate(self, *args):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.npz"
            subprocess.run([sys.executable, "-B", str(PROJECT / "src/main.py"), "--headless",
                            "--results-dir", directory, "--log", str(path), *args],
                           check=True, stdout=subprocess.DEVNULL)
            for filename in ("state_graphs.png", "force_graphs.png"):
                with Image.open(Path(directory) / filename) as image:
                    self.assertEqual(image.format, "PNG")
                    image.verify()
            with np.load(path) as samples:
                return dict(samples)

    def test_configured_duration_and_viewer_forces(self):
        config = read_config("simulation")
        config["duration"] = 0.031
        config["viewer"].update(contact_forces=True, perturb_forces=True)
        with patch.object(sys, "argv", ["main.py"]), patch("main.read_config") as read, \
                patch("mujoco.viewer.launch_passive") as launch, \
                patch.object(History, "plot_results", autospec=True) as plot:
            read.side_effect = lambda name: config if name == "simulation" else read_config(name)
            viewer = launch.return_value
            viewer.opt = mujoco.MjvOption()
            viewer.cam = mujoco.MjvCamera()
            viewer.m = None
            run(parse_args())
            history = plot.call_args.args[0]
            self.assertEqual(len(history.samples["t"]), 31)
            self.assertEqual(len(history.samples["F"]), 2)
            self.assertTrue(viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE])
            self.assertTrue(viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE])

    def test_standing_damps_push_with_shared_weights(self):
        data = self.simulate("--gait", "stand", "--duration", "4", "--push", "30", "0", "0")
        self.assertTrue(data["foot_contacts"].all())
        position = data["X"][:, 3:6]
        displacement = position - position[0]
        self.assertLess(np.max(np.abs(displacement[:, 2])), 0.002)
        self.assertGreater(displacement[:, 0].max(), 0.002)
        # The shared Q penalizes velocity and tilt but leaves x and y unweighted.
        self.assertLess(np.linalg.norm(displacement[:, :2], axis=1).max(), 0.01)
        self.assertGreater(data["X"][:, 9].max(), 0.02)
        self.assertLess(np.linalg.norm(data["X"][-1, 9:12]), 0.001)
        # The force arms need the displaced COM even when commanded speed is zero.
        np.testing.assert_allclose(data["Xref"][-1, 3:5, 0], position[-1, :2], atol=1e-4)
        self.assertLess(np.abs(data["X"][:, :2]).max(), np.deg2rad(1))
        self.assertAlmostEqual(data["measured_forces"][-100:, :, 2].sum(axis=1).mean(), 421.65, delta=1)

    def test_trot_tracks_speed_and_lifts_each_foot(self):
        data = self.simulate("--gait", "trot", "--duration", "2", "--vx", "1")
        self.assertEqual(len(data["t_mpc"]), 80)
        self.assertTrue(np.isfinite(data["X"]).all())
        self.assertTrue(np.all(data["foot_positions"][:, :, 2].max(axis=0) > 0.075))
        self.assertTrue(np.any(~data["foot_contacts"].any(axis=1)))
        np.testing.assert_array_equal(data["F"][~data["contact"]], 0)
        settled = data["X"][data["t"] >= 1.0]
        self.assertAlmostEqual(settled[:, 9].mean(), 1.0, delta=0.05)
        self.assertLess(np.abs(settled[:, :2]).max(), np.deg2rad(4))
