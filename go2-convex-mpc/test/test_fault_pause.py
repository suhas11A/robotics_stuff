"""Check real simulation failures stop physics without closing the viewer."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch
import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np
import follow_goal


class FakeViewer:
    def __init__(self, data):
        self.data = data
        self.cam = SimpleNamespace()
        self.polls = 0
        self.frames = []

    def is_running(self):
        self.polls += 1
        return self.polls <= 24

    def sync(self):
        self.frames.append((float(self.data.time), self.data.qpos.copy()))


class FaultPauseTests(unittest.TestCase):
    def test_blocked_freezes_instead_of_continuing_physics(self):
        original = follow_goal.ProbeWalk.update
        def block(walker, robot, t, *args, **kwargs):
            result = original(walker, robot, t, *args, **kwargs)
            if t >= .01:
                walker.state = 'BLOCKED'
                walker.reason = 'Probe force/stability did not settle within tolerance'
            return result
        output = StringIO()
        with patch('sys.argv', ['follow_goal.py','--headless','--duration','.1']), \
             patch.object(follow_goal.ProbeWalk, 'update', block), redirect_stdout(output):
            follow_goal.main()
        self.assertIn('FROZEN at t=0.010s', output.getvalue())
        self.assertIn('BLOCKED: Probe force', output.getvalue())

    def test_geometry_failure_freezes_physics_and_keeps_viewer_alive(self):
        original = follow_goal.ProbeWalk.update
        seen = []

        def fail_on_control(walker, robot, t, *args, **kwargs):
            if t >= .01:
                raise ValueError('Support margin leaves no usable triangle centroid')
            return original(walker, robot, t, *args, **kwargs)

        def open_viewer(model, data):
            viewer = FakeViewer(data)
            seen.append(viewer)
            return nullcontext(viewer)

        output = StringIO()
        with patch('sys.argv', ['follow_goal.py']), \
             patch.object(follow_goal.ProbeWalk, 'update', fail_on_control), \
             patch.object(follow_goal.mujoco.viewer, 'launch_passive', open_viewer), \
             patch.object(follow_goal.time, 'sleep'), redirect_stdout(output):
            follow_goal.main()
        self.assertIn('SIMULATION FROZEN', output.getvalue())
        self.assertIn('ValueError: Support margin', output.getvalue())
        self.assertIn('final state: FROZEN', output.getvalue())
        frozen = [frame for frame in seen[0].frames if frame[0] >= .01]
        self.assertGreater(len(frozen), 2)
        self.assertAlmostEqual(frozen[0][0], .01)
        for t, q in frozen:
            self.assertEqual(t, frozen[0][0])
            np.testing.assert_array_equal(q, frozen[0][1])

    def test_headless_failure_stops_cleanly_and_logs_reason(self):
        original = follow_goal.ProbeWalk.update

        def fail_on_control(walker, robot, t, *args, **kwargs):
            if t >= .01:
                raise RuntimeError('injected controller failure')
            return original(walker, robot, t, *args, **kwargs)

        with tempfile.TemporaryDirectory() as folder:
            logfile = Path(folder)/'failure.csv'
            output = StringIO()
            with patch('sys.argv', ['follow_goal.py', '--headless', '--duration', '.03', '--log', str(logfile)]), \
                 patch.object(follow_goal.ProbeWalk, 'update', fail_on_control), redirect_stdout(output):
                follow_goal.main()
            with logfile.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[-1]['state'], 'FROZEN')
            self.assertAlmostEqual(float(rows[-1]['time']), .01)
            self.assertEqual(rows[-1]['reason'], 'RuntimeError: injected controller failure')
            self.assertIn('Headless run stopped', output.getvalue())


if __name__ == '__main__':
    unittest.main()
