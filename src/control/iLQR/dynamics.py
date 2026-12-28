"""Nonlinear SRB model from rigidBodyDerivative.m, get_Jacobians.m and get_AB.m."""

from math import cos, sin

import numpy as np

from utils.rotation import skew_symmetric


class RigidBodyDynamics:
    """World angular velocity, ZYX Euler angles and fixed contact arms per stage."""

    def __init__(self, robot, gravity, substeps):
        self.mass = float(robot["mass"])
        self.inertia = np.asarray(robot["body_inertia"], dtype=float)
        self.inverse = np.linalg.inv(self.inertia)
        self.gravity = gravity
        self.substeps = substeps

    def step(self, x, u, moments, dt, *, linearize=False):
        """u stacks stance forces only. moments stacks their skew(r) blocks."""
        h = dt / self.substeps
        torque = moments @ u
        acceleration = u.reshape(-1, 3).sum(axis=0) / self.mass
        # MATLAB uses p.g as a parameter. State 13 is a constant placeholder.
        acceleration[2] += self.gravity
        if linearize:
            A = np.eye(13)
            B = np.zeros((13, u.size))

        x = x.copy()
        for _ in range(self.substeps):
            phi, theta, psi = x[:3]
            sp, cp = sin(phi), cos(phi)
            st, ct = sin(theta), cos(theta)
            sy, cy = sin(psi), cos(psi)
            rotation = np.array([
                [cy*ct, cy*st*sp - sy*cp, cy*st*cp + sy*sp],
                [sy*ct, sy*st*sp + cy*cp, sy*st*cp - cy*sp],
                [-st, ct*sp, ct*cp],
            ])
            inertia = rotation @ self.inertia @ rotation.T
            inverse = rotation @ self.inverse @ rotation.T
            omega = x[6:9]
            cross = skew_symmetric(omega)
            momentum = inertia @ omega
            angular_acc = inverse @ (torque - cross @ momentum)
            rates = np.array([[cy/ct, sy/ct, 0.], [-sy, cy, 0.], [cy*st/ct, sy*st/ct, 1.]])
            rpy_dot = rates @ omega

            if linearize:
                # Differentiate the Euler rates, then I*omega_dot + omega x I*omega.
                Ac = np.zeros((13, 13))
                Ac[:3, 1] = [rpy_dot[0]*st/ct, 0., rpy_dot[0]/ct]
                Ac[:3, 2] = [rpy_dot[1]/ct, -rpy_dot[0]*ct, rpy_dot[1]*st/ct]
                Ac[:3, 6:9] = rates
                Ac[3:6, 9:12] = np.eye(3)
                # dR/dangle = skew(world rotation axis) R.
                for j, axis in enumerate((rotation[:, 0], (-sy, cy, 0.), (0., 0., 1.))):
                    S = skew_symmetric(axis)
                    dI = S @ inertia - inertia @ S
                    Ac[6:9, j] = -inverse @ (dI @ angular_acc + cross @ (dI @ omega))
                Ac[6:9, 6:9] = inverse @ (skew_symmetric(momentum) - cross @ inertia)
                Bc = np.zeros_like(B)
                Bc[6:9] = inverse @ moments
                Bc[9:12] = np.tile(np.eye(3) / self.mass, u.size // 3)
                # Same input throughout all Forward Euler substeps.
                A += h * (Ac @ A)
                B += h * (Ac @ B + Bc)

            x[:3] += h * rpy_dot
            x[3:6] += h * x[9:12]
            x[6:9] += h * angular_acc
            x[9:12] += h * acceleration
        if linearize:
            return x, A, B
        return x
