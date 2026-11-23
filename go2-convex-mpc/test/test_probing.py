"""Geometry, proprioceptive force sign and event-sequence regression checks."""
import unittest
import numpy as np
from convex_mpc.probing import ProbeConfig, ProbeWalk, support_triangle, estimate_contact_forces, LEGS


class Robot:
    def __init__(self):
        self.feet = np.array([[.2,.14,.02],[.2,-.14,.02],[-.2,.14,.02],[-.2,-.14,.02]])
        self.pos_com_world = np.array([0.,0.,.27])
        self.vel_com_world = np.zeros(3)
        self.R_body_to_world = np.eye(3)
        self.current_config = self
        self.base_pos = self.pos_com_world
        self.J = np.array([[.2,.03,.01],[.04,.25,.02],[.02,.01,.3]])
        self.h = np.arange(18)*.05
    def get_foot_placement_in_world(self):
        return self.feet.copy()
    def get_single_foot_state_in_world(self, leg):
        return self.feet[LEGS.index(leg)].copy(), np.zeros(3)
    def compute_com_x_vec(self):
        return np.r_[self.pos_com_world, np.zeros(9)]
    def get_hip_offset(self, leg):
        return self.feet[LEGS.index(leg)]-self.pos_com_world
    def compute_3x3_foot_Jacobian_world(self, leg):
        return self.J
    def compute_bias_torques(self):
        return self.h


class ProbingTests(unittest.TestCase):
    def test_cycle_boundary_keeps_verified_anchors_and_detects_stance_slip(self):
        robot = Robot()
        walker = ProbeWalk(ProbeConfig(probe_around=False))
        walker.update(robot, 0., np.zeros((4,3)), (.04,0.))
        anchors = walker.anchors.copy()
        walker._transition('IDLE', 1.)
        robot.feet[2,0] += .04
        walker.update(robot, 1., np.zeros((4,3)))
        np.testing.assert_array_equal(walker.anchors, anchors)
        with self.assertRaisesRegex(RuntimeError, 'Stance slip on RL'):
            walker.update(robot, 1.11, np.zeros((4,3)))

    def test_next_cycle_restores_nominal_footprint_shape(self):
        robot = Robot()
        walker = ProbeWalk(ProbeConfig(probe_around=False))
        walker.update(robot, 0., np.zeros((4,3)), (.04,0.))
        shape = walker.targets[:,:2]-walker.targets[:,:2].mean(axis=0)
        # Accepted touchdown errors are real anchors, but must not become
        # the nominal geometry for every subsequent step.
        robot.feet[2,0] -= .02
        walker.anchors = robot.feet.copy()
        walker._transition('IDLE', 1.)
        walker.update(robot, 1., np.zeros((4,3)), (.04,0.))
        np.testing.assert_allclose(walker.targets[:,:2]-walker.targets[:,:2].mean(axis=0), shape)

    def test_short_around_lift_preserves_step_and_return_clearance(self):
        robot=Robot()
        walker=ProbeWalk(ProbeConfig(clearance=.04, around_clearance=.02))
        walker.update(robot,0.,np.zeros((4,3)),(.04,0.))
        point=walker.point.copy()
        self.assertAlmostEqual(walker._hover(point)[2]-point[2],.04)
        walker.point_index=1
        self.assertAlmostEqual(walker._hover(point)[2]-point[2],.02)
        walker.returning=True
        self.assertAlmostEqual(walker._hover(point)[2]-point[2],.04)
        with self.assertRaises(ValueError):
            ProbeConfig(clearance=.02, around_clearance=.04)

    def test_margin_is_in_metres_and_excludes_removed_leg(self):
        robot = Robot()
        A,b,center = support_triangle(robot.feet[1:,:2], .015)
        self.assertTrue(np.all(A@center < b))
        self.assertTrue(np.any(A@robot.feet[0,:2] > b))
        self.assertTrue(np.allclose(np.linalg.norm(A, axis=1), 1))
        A0,b0,_ = support_triangle(robot.feet[1:,:2], 0.)
        np.testing.assert_allclose(A,A0)
        np.testing.assert_allclose(b0-b, .015)

    def test_equation_7_bias_compensation_and_force_sign(self):
        robot = Robot()
        f = np.array([[1,2,35],[-1,-3,40],[2,0,20],[0,1,30.]])
        tau = np.array([robot.h[6+3*i:9+3*i]-robot.J.T@f[i] for i in range(4)])
        np.testing.assert_allclose(estimate_contact_forces(robot,tau), f, atol=1e-12)
        robot.J[:] = 0
        self.assertTrue(np.all(np.isnan(estimate_contact_forces(robot,tau))))

    def test_one_leg_at_a_time_full_cycle_and_probe_around(self):
        robot = Robot()
        config = ProbeConfig(swing_duration=.02, retract_duration=.01,
                             clearance=.002, descent_speed=.1, hold_time=.015,
                             shift_hold=.01, settle_time=.01)
        walk = ProbeWalk(config)
        forces = np.zeros((4,3))
        command = walk.update(robot,0.,forces)
        accepted, probes = [], []
        previous_state = walk.state
        for step in range(1,6000):
            t=step*.005
            # Ideal tracking environment, no contact until the foot meets z=.02.
            robot.pos_com_world[:] = command.com
            if command.active_leg is not None:
                i=command.active_leg
                robot.feet[i] = command.feet[i]
                if walk.state == 'DESCEND' and robot.feet[i,2] <= .02:
                    robot.feet[i,2] = .02
                    forces[i] = [0,0,8]
                elif walk.state == 'PROBE':
                    robot.feet[i,2] = .02
                    forces[i] = config.force_world
                else:
                    forces[i] = 0
            command = walk.update(robot,t,forces,(.04,0),0.)
            self.assertLessEqual(np.sum(command.contacts==0),1)
            if command.support_A is not None:
                self.assertTrue(np.all(command.support_A@robot.pos_com_world[:2] <= command.support_b+1e-8))
            if walk.state == 'PROBE' and previous_state != 'PROBE':
                probes.append(LEGS[walk.active])
            if walk.state == 'SETTLE' and previous_state != 'SETTLE':
                accepted.append(LEGS[walk.active])
            previous_state = walk.state
            if walk.iterations:
                break
        self.assertEqual(walk.iterations,1)
        self.assertEqual(accepted,list(LEGS))
        self.assertEqual(probes,[leg for leg in LEGS for _ in range(6)])
        np.testing.assert_allclose(robot.feet[:,:2],Robot().feet[:,:2]+[.04,0], atol=1e-7)

    def test_collapse_retracts_before_retry_and_bad_force_is_not_accepted(self):
        robot = Robot()
        walk = ProbeWalk(ProbeConfig(probe_around=False))
        walk.update(robot,0.,np.zeros((4,3)),(.04,0))
        walk.contact_position = robot.feet[0].copy()
        walk._transition('PROBE',1.)
        robot.feet[0,2] -= .04
        command = walk.update(robot,1.01,np.tile([0,0,35.],(4,1)))
        self.assertEqual(walk.state,'RETRACT')
        self.assertEqual(command.contacts.tolist(),[0,1,1,1])
        self.assertEqual(walk.attempt,0)
        self.assertEqual(walk.iterations,0)
        # A force smaller than the requested one must timeout, not validate.
        robot.feet[0] = walk.contact_position
        walk._transition('PROBE',2.)
        walk.update(robot,4.1,np.tile([0,0,10.],(4,1)))
        self.assertEqual(walk.state,'RETRACT')
        self.assertTrue(walk.returning)
        self.assertIn('force',walk.reason)

    def test_exhausted_search_returns_to_safe_and_stops(self):
        robot=Robot()
        config=ProbeConfig(probe_around=False, search_radius=0., clearance=.002,
                           swing_duration=.02, retract_duration=.01,
                           descent_speed=.1, max_descent=.006,
                           shift_hold=.01, settle_time=.01)
        walk=ProbeWalk(config)
        original=robot.feet[0].copy()
        forces=np.zeros((4,3))
        command=walk.update(robot,0.,forces,(.04,0.))
        for k in range(1,1000):
            robot.pos_com_world[:]=command.com
            if command.active_leg is not None:
                robot.feet[command.active_leg]=command.feet[command.active_leg]
            forces[:]=0.
            if walk.returning and walk.state=='DESCEND' and robot.feet[0,2]<=original[2]:
                robot.feet[0,2]=original[2]
                forces[0,2]=8.
            command=walk.update(robot,k*.005,forces,(.04,0.))
            if walk.state=='BLOCKED':
                break
        self.assertEqual(walk.state,'BLOCKED')
        self.assertEqual(walk.iterations,0)
        np.testing.assert_allclose(robot.feet[0],original,atol=1e-9)
        np.testing.assert_array_equal(command.contacts,np.ones(4))


if __name__ == '__main__':
    unittest.main()
