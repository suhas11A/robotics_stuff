"""Solve actual QPs to check triangle, force, torque and contact constraints."""
from types import SimpleNamespace
import unittest
import numpy as np
from convex_mpc.centroidal_mpc import CentroidalMPC
from convex_mpc.com_trajectory import ComTraj
from convex_mpc.probing import ProbeCommand, support_triangle, LEGS


class Robot:
    def __init__(self):
        self.feet = np.array([[.2,.14,0],[.2,-.14,0],[-.2,.14,0],[-.2,-.14,0.]])
        self.pos_com_world = np.array([0.,0.,.27])
        self.data = SimpleNamespace(Ig=SimpleNamespace(mass=15.,inertia=np.diag([.3,.5,.6])))
    def compute_com_x_vec(self):
        return np.r_[self.pos_com_world,np.zeros(9)].reshape(12,1)
    def get_foot_placement_in_world(self):
        return self.feet
    def compute_bias_torques(self):
        return np.zeros(18)
    def compute_3x3_foot_Jacobian_world(self,leg):
        return np.diag([.1,.1,.15])


class ProbeMPCTests(unittest.TestCase):
    def test_leg_switches_keep_sparsity_and_enforce_constraints(self):
        robot = Robot()
        traj = ComTraj.__new__(ComTraj)
        command = ProbeCommand(np.ones(4),robot.feet,np.zeros((4,3)),robot.pos_com_world,0,None)
        traj.generate_probe_traj(robot,command)
        limits=np.full(12,20.)
        mpc=CentroidalMPC(robot,traj,state_weights=[300,300,200,100,100,60,30,30,15,10,10,10],torque_limits=limits)
        for leg in range(4):
            A,b,center=support_triangle(robot.feet[np.arange(4)!=leg,:2])
            robot.pos_com_world[:2]=center
            command=ProbeCommand(np.ones(4),robot.feet,np.zeros((4,3)),robot.pos_com_world.copy(),0,leg,A,b,np.array([0,0,35.]),.02)
            traj.generate_probe_traj(robot,command)
            solution=mpc.solve_QP(robot,traj,probing=command)['x'].full().reshape(-1)
            x=solution[:12*traj.N].reshape(traj.N,12)
            u=solution[12*traj.N:].reshape(traj.N,12)
            self.assertTrue(np.all(x[:,:2]@A.T <= b+1e-4))
            self.assertLess(np.linalg.norm(u[0,3*leg:3*leg+3]-command.force_target),5.)
            self.assertTrue(np.all(np.abs(u.reshape(traj.N,4,3)*[.1,.1,.15]) <=20.0001))
            command.contacts[leg]=0
            command.force_target=None
            traj.generate_probe_traj(robot,command)
            solution=mpc.solve_QP(robot,traj,probing=command)['x'].full().reshape(-1)
            u=solution[12*traj.N:].reshape(traj.N,12)
            np.testing.assert_allclose(u[:,3*leg:3*leg+3],0.,atol=1e-4)
        # Ordinary callers keep their existing solve signature and can disable
        # all probing constraints after contact/leg transitions.
        command.contacts[:]=1
        traj.generate_probe_traj(robot,command)
        self.assertTrue(np.all(np.isfinite(mpc.solve_QP(robot,traj)['x'].full())))


if __name__ == '__main__':
    unittest.main()
