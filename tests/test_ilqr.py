"""Run with python -m unittest discover -s tests, without a MuJoCo viewer."""

import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from control.iLQR.constraints import force_constraints, solve_subqp
from control.iLQR.controller import ILQRController
from control.iLQR.dynamics import RigidBodyDynamics
from utils.rotation import skew_symmetric


ROBOT = {"mass": 43., "body_inertia": np.diag([.41, 2.1, 2.1])}


def controller(k):
    config = yaml.safe_load((ROOT / "config/mpc.yaml").read_text(encoding="utf-8"))
    return ILQRController(dict(config, k=k), ROBOT, -9.8)


def matlab_trot():
    # MATLAB/iLQR/main.m, first solve. 20 nodes including now, 19 controls.
    t = .025 * np.arange(20)
    ref = np.zeros((13, 20))
    ref[3], ref[5], ref[9], ref[12] = 5*t**2, .6, 10*t, -9.8
    state = dict(rpy=np.zeros(3), position=ref[3:6, 0], angular_velocity=np.zeros(3),
                 linear_velocity=np.zeros(3))
    contact = (np.arange(19) + np.array([[0], [6], [6], [0]])) % 12 < 5
    hips = np.array([[.365, .12, 0], [.365, -.12, 0], [-.365, .12, 0], [-.365, -.12, 0]])
    feet = hips.copy()
    arms = np.empty((19, 4, 3))
    for i, swing in enumerate(~contact.T):
        feet[swing, 0] = hips[swing, 0] + ref[3, i] + .06 * ref[9, i]
        arms[i] = feet - ref[3:6, i]
    return state, ref[:, 1:], contact, arms


class TestILQR(unittest.TestCase):
    def test_matlab_cold_and_warm_start(self):
        # Reference outputs from MATLAB R2025a solve_iLQR, using quadprog.
        mpc = controller(19)
        args = matlab_trot()
        first = mpc.compute_forces(*args)
        np.testing.assert_allclose(first[[0, 3]], [[6., 6., 10.], [215.94719808, 77.70634918, 359.9119968]],
                                   atol=1e-7, rtol=0)
        np.testing.assert_allclose([s["J_candidate"] for s in mpc.solver_log],
                                   [19.66289657639, 14.97697055281, 14.23214766344, 14.06788277009,
                                    14.02236360336], rtol=1e-9)
        self.assertEqual([s["active_count"] for s in mpc.solver_log], [0, 31, 45, 43, 45])
        warm = mpc.compute_forces(*args)
        self.assertEqual(mpc.iterations, 4)
        self.assertAlmostEqual(mpc.objective, 14.21861066209, places=8)
        np.testing.assert_allclose(warm[3], [225.26659524, 79.81101206, 375.44432539], rtol=1e-9)

    def test_discrete_jacobians(self):
        model = RigidBodyDynamics(ROBOT, -9.8, 3)
        x = np.array([.3, -.2, .4, 0., 0., .55, 1., -.1, .8, .6, 0., -.1, -9.8])
        u = np.array([30., -5., 200., -20., 15., 160.])
        moments = np.hstack([skew_symmetric(r) for r in ([.4, .2, -.55], [-.4, -.2, -.55])])
        _, A, B = model.step(x, u, moments, .017, linearize=True)

        def rollout(v):
            return model.step(v[:13], v[13:], moments, .017)

        z = np.r_[x, u]
        eps = 1e-5
        numerical = np.column_stack([(rollout(z + d) - rollout(z - d))/(2*eps)
                                     for d in eps * np.eye(z.size)])
        np.testing.assert_allclose(np.hstack((A, B)), numerical, atol=1e-8)

    def test_force_and_trust_bounds(self):
        G, h = force_constraints(1, .6, 10., 666.)
        u = np.array([6., 0., 10.])
        step = solve_subqp(np.eye(3), np.array([-100., -100., 0.]), G, h - G @ u, 2., 100, 1e-7)
        np.testing.assert_allclose(step, [1.2, 2., 2.], atol=1e-9)

    def test_reject_incomplete_forward_pass(self):
        mpc = controller(19)
        mpc.opts.update(max_iter=1, qp_max_iter=1)
        state, ref, contact, arms = matlab_trot()
        mpc.compute_forces(state, ref, contact, arms)
        log = mpc.solver_log[0]
        self.assertFalse(log["accepted"])
        self.assertIn("qp_max_iter", log["failure"])
        self.assertEqual(mpc.objective, log["J_before"])
        self.assertGreater(log["mu2_after"], log["mu2_before"])
        np.testing.assert_allclose(mpc.forces[:, :, 2], contact.T * (43 * 9.8 / 2))

    def test_variable_grid_and_flight(self):
        state, ref, contact, arms = matlab_trot()
        mpc = controller(19)
        intervals = np.linspace(.004, .025, 19)
        state["time"] = 0.
        mpc.compute_forces(state, ref, contact, arms, intervals)
        np.testing.assert_array_equal(mpc.forces[~contact.T], 0.)
        f = mpc.forces[contact.T]
        self.assertTrue(np.all((f[:, 2] >= 10.-1e-7) & (f[:, 2] <= 666.+1e-7)))
        self.assertTrue(np.all(np.abs(f[:, :2]) <= .6 * f[:, 2:] + 1e-7))
        self.assertLess(mpc.objective, mpc.solver_log[0]["J_before"])
        # A replan inside the first interval must not skip the current force.
        shifted = mpc._warm_start(contact.T, intervals, .002)
        np.testing.assert_allclose(shifted[0], mpc.forces[0], atol=1e-7)
        mpc.compute_forces(state, ref, np.zeros_like(contact), arms, intervals)
        self.assertEqual(mpc.iterations, 0)
        np.testing.assert_array_equal(mpc.forces, 0.)
        self.assertTrue(np.isfinite(mpc.objective))
