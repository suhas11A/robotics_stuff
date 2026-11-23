"""Stance feedback must restore anchors without holding a collapsing probe."""
import unittest
import numpy as np
from convex_mpc.leg_controller import LegController
from convex_mpc.probing import ProbeWalk, ProbeConfig
from test_probing import Robot


class StanceControlTests(unittest.TestCase):
    def test_restoring_torque_and_force_only_probe(self):
        robot = Robot()
        walker = ProbeWalk(ProbeConfig(probe_around=False))
        walker.update(robot, 0., np.zeros((4,3)), (.04,0.))
        walker.contact_position = robot.feet[0].copy()
        walker._transition('PROBE', 1.)
        command = walker.command(1.)
        robot.feet[2,0] += .01
        robot.feet[0,2] -= .02
        control = LegController()
        force = np.array([0.,0.,35.])
        support = control.compute_probe_torque('RL',robot,command,force)
        baseline = robot.h[12:15]-robot.J.T@force
        np.testing.assert_allclose(support.tau-baseline, robot.J.T@[-6.,0.,0.])
        probe = control.compute_probe_torque('FL',robot,command,force)
        np.testing.assert_allclose(probe.tau, robot.h[6:9]-robot.J.T@force)


if __name__ == '__main__':
    unittest.main()
