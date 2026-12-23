import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np
from scipy.linalg import expm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from control.leg_controller import LegController
from control.convexMPC.controller import ConvexMPCController
from control.stance_leg_controller import StanceLegController
from control.swing_leg_controller import SwingLegController
from main import MujocoSim, StateEstimator, read_config
from planning.footstep_planner import FootstepPlanner
from planning.gait_scheduler import GaitScheduler
from utils.rotation import rotation_z


class LegControllerTest(unittest.TestCase):
    def test_world_reference_in_rotating_trunk(self):
        omega = 2.5
        base_v = np.array([1.2, -.6, .2])
        origin = np.array([1., -.4, .5])
        p = np.array([.1, -.3, .4])
        v = np.array([-.2, .1, 1.])
        a = np.array([.4, .7, -.9])
        state = dict(rotation=rotation_z(.3), trunk_position=origin,
                     base_velocity=np.r_[base_v, 0., 0., omega])
        pos, vel, acc = SwingLegController.body_reference(state, p, v, a)

        def relative(t):
            offset = p + t * v + .5 * t**2 * a - (origin + t * base_v)
            return rotation_z(.3 + t * omega).T @ offset

        dt = 1e-4
        np.testing.assert_allclose(pos, relative(0))
        np.testing.assert_allclose(vel, (relative(dt) - relative(-dt)) / (2 * dt), atol=1e-7)
        np.testing.assert_allclose(acc, (relative(dt) + relative(-dt) - 2 * pos) / dt**2, atol=1e-6)

    def test_swing_equations_and_variable_gain(self):
        swing = SwingLegController(dict(natural_frequency=[10, 20, 30],
                                        kd_cartesian=[2, 3, 4],
                                        touchdown_depth=0, search_speed=0.25), 0.05)
        rot = rotation_z(0.6)
        swing.duration[0] = 0.2
        swing.start[0] = [0.1, -0.1, 0.2]
        swing.target[0] = [0.3, 0.2, 0.2]
        p, v, a = swing.trajectory(0, 0.1)
        self.assertAlmostEqual(p[2], 0.25)
        delta = np.array([0.01, -0.02, 0.03])
        mass = np.array([[2., 0.1, 0.], [0.1, 1., 0.], [0., 0., 0.5]])
        dq = np.array([0.1, -0.3, 0.05])
        jdot_dq = np.array([0., 0.5, 1.])
        bias = np.array([1., 2., -3.])
        # With a nonsingular leg Jacobian, J.T Lambda = M inv(J).
        for length in (0.3, 0.6):
            J = np.array([[length, 0., 0.1], [0., 0.4, 0.], [0.1, 0., 0.5]])
            state = dict(time=0.1, rotation=rot, base_velocity=np.zeros(6), trunk_position=np.zeros(3),
                         foot_positions_world=[p - rot @ delta], foot_jacobians_world=[rot @ J],
                         dq=[dq], jdot_dq_body=[jdot_dq], leg_inertia=[mass], leg_bias=[bias])
            inv_j = np.linalg.inv(J)
            apparent = inv_j.T @ mass @ inv_j
            kp = np.array([100., 400., 900.]) * apparent.diagonal()
            pd = kp * delta + [2., 3., 4.] * (rot.T @ v - J @ dq)
            expected = J.T @ pd + mass @ inv_j @ (rot.T @ a - jdot_dq) + bias
            np.testing.assert_allclose(swing.compute_torque(state, 0), expected, atol=1e-10)
        singular = swing.operational_inertia(np.diag([1., 0., 1.]), np.eye(3))
        np.testing.assert_allclose(singular, np.diag([1., 0., 1.]))

    def test_leg_dynamics_with_moving_base(self):
        config = read_config("simulation")
        sim = MujocoSim(PROJECT / config["world"], config)
        estimator = StateEstimator(sim.model)
        sim.reset_on_ground(read_config("robot")["joint_angles"], estimator)
        m, d = sim.model, sim.data
        d.qpos[3:7] = [1., .11, -.3, -.12]
        d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
        d.qvel[:] = np.random.default_rng(42).normal(size=m.nv)
        mujoco.mj_forward(m, d)
        state = estimator.update(d)
        eps = 1e-6
        matrices = []
        for dt in (-eps, eps):
            other = mujoco.MjData(m)
            other.qpos[:] = d.qpos
            mujoco.mj_integratePos(m, other.qpos, d.qvel, dt)
            mujoco.mj_forward(m, other)
            sample = estimator.update(other)
            matrices.append(sample["rotation"].T @ sample["foot_jacobians_world"])
        jdot = (matrices[1] - matrices[0]) / (2 * eps)
        np.testing.assert_allclose(state["jdot_dq_body"], np.einsum("lij,lj->li", jdot, state["dq"]),
                                   atol=1e-8)
        d.qvel[:6] = 0
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(state["leg_bias"], d.qfrc_bias[estimator.qvel_ids], atol=1e-10)

    def test_stance_is_only_the_ground_reaction_mapping(self):
        J = np.array([[.1, -.2, 0.], [.4, 0., 0.], [.1, -.1, .3]])
        rot = rotation_z(-.45)
        grf = np.array([16., -23., 154.])
        state = dict(rotation=rot, contact_jacobians_world=[rot @ J])
        tau = StanceLegController().compute_torque(state, 0, grf)
        np.testing.assert_allclose(tau, J.T @ (rot.T @ -grf), atol=1e-12)

    def test_early_and_late_touchdown(self):
        gait = dict(gait=1, t_stance=.06, t_swing=.24, swing_height=.055)
        scheduler = GaitScheduler(dict(k=20, control_dt=.025), gait)
        legs = LegController(read_config("robot"), gait, np.full(4, .038), 0.)
        state = dict(time=0., foot_positions_world=np.zeros((4, 3)), foot_contacts=np.ones(4, bool))

        def advance(t, contacts):
            state.update(time=t, foot_contacts=np.array(contacts, bool))
            legs.update_contacts(state, *scheduler.current_phase(t))
            plan, steps = scheduler.predict(t)
            return legs.contact_plan(plan), steps

        plan, steps = advance(0., [1, 1, 1, 1])
        np.testing.assert_array_equal(plan[:, 0], [1, 0, 0, 1])
        np.testing.assert_allclose(steps[:3], [.025, .025, .01])
        advance(.06, [0, 0, 0, 0])
        self.assertAlmostEqual(legs.swing.duration[0], .24)
        plan, _ = advance(.14, [0, 1, 0, 0])
        np.testing.assert_array_equal(plan[:, 0], [0, 1, 0, 0])
        plan, _ = advance(.15, [0, 1, 0, 0])
        self.assertFalse(plan[2, 0])
        self.assertLess(legs.swing.trajectory(2, .152)[1][2], 0.)
        plan, _ = advance(.155, [0, 1, 1, 0])
        self.assertTrue(plan[2, 0])

    def test_split_intervals_reproduce_direct_integrated_cost(self):
        config = dict(read_config("mpc"), k=4)
        robot = dict(mass=43., body_inertia=np.diag([.41, 2.1, 2.1]))
        mpc = ConvexMPCController(config, robot, -9.81)
        contact, dt = GaitScheduler(config, dict(gait=1, t_stance=.06, t_swing=.06)).predict(0.)
        x0 = np.zeros(13)
        x0[2] = .24
        x0[12] = -9.81
        ref = np.zeros((13, 4))
        ref[2] = [.26, .28, .30, .32]
        rng = np.random.default_rng(7)
        arms = rng.uniform(-.5, .5, (4, 4, 3))
        H, g = mpc.get_qp(x0, ref, arms, contact, dt)
        u = rng.uniform(10., 200., 3 * contact.sum())

        def rollout(forces):
            x = x0.copy()
            cost = 0.
            cursor = 0
            for k, step in enumerate(dt):
                feet = arms[k, contact[:, k]]
                force = forces[cursor:cursor + 3 * len(feet)]
                cursor += force.size
                # Independent ZOH transition from the augmented exponential, Eq. (25).
                aug = np.zeros((13 + force.size, 13 + force.size))
                aug[:13, :13] = mpc.get_a(ref)
                if force.size:
                    yaw = x0[2] if k == 0 else ref[2, k - 1]
                    aug[:13, 13:] = mpc.get_b(yaw, feet)
                x = (expm(step * aug) @ np.r_[x, force])[:13]
                cost += step / config["control_dt"] * (
                    config["state_weights"] @ (x - ref[:, k])**2 + config["force_weight"] * (force @ force))
            return cost

        self.assertAlmostEqual(.5 * u @ H @ u + g @ u, rollout(u) - rollout(np.zeros_like(u)))

    def test_paper_foothold_uses_com_velocity_in_a_turn(self):
        hips = np.array([[.3, .1, 0.]] * 4)
        planner = FootstepPlanner(hips, .06, 0.)
        ref = np.zeros((13, 2))
        ref[[2, 3, 4, 5, 8, 9], 0] = [np.pi / 2, 1., 2., .5, 1., 2.]
        ref[:, 1] = ref[:, 0]
        ref[3, 1] += .05
        state = dict(foot_positions_world=np.zeros((4, 3)), position=np.array([.95, 2., .5]))
        contact = np.ones((4, 2), dtype=bool)
        contact[0, 0] = False
        arms = planner.get_lever_arms(state, ref, contact)
        np.testing.assert_allclose(arms[1, 0], [-.1 + .06, .3, -.5])
        legs = LegController(read_config("robot"), read_config("gait"), np.full(4, .038), 0.)
        legs.contact = contact[:, 0]
        legs.scheduled = contact[:, 0]
        legs.update_plan(contact, ref, arms, np.zeros((4, 3)))
        np.testing.assert_allclose(legs.swing.target[0, :2], [1. - .1 + .06, 2. + .3])
