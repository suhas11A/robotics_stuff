"""A configurable goal-following instance of the reusable probing controller.

Run from the repository root: python follow_goal.py
Drag the red goal. For a repeatable headless run:
  python follow_goal.py --headless --goal -1.7 0 --duration 60 --log outputs/probe.csv
"""
import argparse
from contextlib import nullcontext
import csv
import math
from pathlib import Path
import time

import mujoco as mj
import mujoco.viewer
import numpy as np

from convex_mpc.go2_robot_data import PinGo2Model
from convex_mpc.mujoco_model import MuJoCo_GO2_Model
from convex_mpc.com_trajectory import ComTraj
from convex_mpc.centroidal_mpc import CentroidalMPC
from convex_mpc.leg_controller import LegController
from convex_mpc.probing import ProbeConfig, ProbeWalk, LEGS, estimate_contact_forces

# User settings: force is upward ground reaction; the foot presses downward.
PROBE_FORCE_N = 15.0
PROBE_FORCE_WORLD = (0.0, 0.0, PROBE_FORCE_N)
PROBE_FORCE_TOLERANCE_N = 5.0
PROBE_HOLD_SECONDS = 0.10
PROBE_AROUND = True
STEP_CLEARANCE_M = 0.04
AROUND_CLEARANCE_M = 0.02
DESCENT_SPEED_MPS = 0.05
SWING_DURATION_S = 0.30
MAX_SWING_SPEED_MPS = 0.45
SUPPORT_MARGIN_M = 0.015
STANCE_SLIP_LIMIT_M = 0.03
STANCE_SLIP_HOLD_S = 0.10
STEP_LENGTH_M = 0.08    
YAW_STEP_RAD = math.radians(5.0)
GOAL_TOLERANCE_M = 0.15
HEADING_TOLERANCE_RAD = math.radians(5.0)
BODY_HEIGHT_M = 0.27
START_XY = (-0.3, 0.0)
SCENE = "scene_planks_split_tighter.xml"

SIM_DT = 0.001
CONTROL_DT = 0.005
MPC_DT = 0.02
HORIZON_STEPS = 16
MPC_STATE_WEIGHTS = [300, 300, 200, 100, 100, 60, 30, 30, 15, 10, 10, 10]
TAU_LIMITS = 0.9 * np.tile([23.7, 23.7, 45.43], 4)


def make_goal_scene():
    folder = Path(__file__).resolve().parent / "models/MJCF/go2"
    source = folder / SCENE
    destination = folder / "scene_goal.xml"
    text = source.read_text()
    if 'name="goal"' not in text:
        goal = '''<body name="goal" mocap="true" pos="0 0 0.1">
          <geom name="goal_geom" type="sphere" size="0.1" rgba="1 0 0 1"
                contype="0" conaffinity="0"/>
        </body>'''
        if "</worldbody>" not in text:
            raise RuntimeError("Scene has no worldbody")
        text = text.replace("</worldbody>", goal + "\n</worldbody>", 1)
    destination.write_text(text)
    return destination


def step_toward_goal(go2, goal_xy):
    delta = np.asarray(goal_xy)-go2.pos_com_world[:2]
    distance = np.linalg.norm(delta)
    if distance <= GOAL_TOLERANCE_M:
        return np.zeros(2), 0.0
    yaw = float(go2.compute_com_x_vec().reshape(-1)[5])
    error = math.atan2(math.sin(math.atan2(delta[1], delta[0])-yaw),
                       math.cos(math.atan2(delta[1], delta[0])-yaw))
    if abs(error) > HEADING_TOLERANCE_RAD:
        return np.zeros(2), float(np.clip(error, -YAW_STEP_RAD, YAW_STEP_RAD))
    length = min(STEP_LENGTH_M, max(0.0, distance-GOAL_TOLERANCE_M))
    return length*np.array([math.cos(yaw), math.sin(yaw)]), 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--goal", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--duration", type=float, default=0.0, help="simulation seconds; 0 is unlimited")
    parser.add_argument("--log", type=Path, help="optional CSV telemetry")
    args = parser.parse_args()
    if args.headless and args.duration <= 0:
        parser.error("headless runs need a positive --duration")

    go2 = PinGo2Model()
    sim = MuJoCo_GO2_Model()
    sim.model = mj.MjModel.from_xml_path(str(make_goal_scene()))
    sim.data = mj.MjData(sim.model)
    sim.base_bid = sim.model.body("base_link").id
    sim.model.opt.timestep = SIM_DT
    q = go2.current_config.get_q()
    q[:2] = START_XY
    sim.update_with_q_pin(q)
    goal_id = sim.model.body("goal").mocapid[0]
    sim.data.mocap_pos[goal_id] = [*(args.goal or START_XY), 0.1]
    sim.data.mocap_quat[goal_id] = [1, 0, 0, 0]
    mj.mj_forward(sim.model, sim.data)
    sim.update_pin_with_mujoco(go2)
    config = ProbeConfig(force_world=PROBE_FORCE_WORLD,
                         force_tolerance=PROBE_FORCE_TOLERANCE_N,
                         hold_time=PROBE_HOLD_SECONDS, probe_around=PROBE_AROUND,
                         support_margin=SUPPORT_MARGIN_M, body_height=BODY_HEIGHT_M,
                         stance_slip_distance=STANCE_SLIP_LIMIT_M,
                         stance_slip_hold=STANCE_SLIP_HOLD_S,
                         clearance=STEP_CLEARANCE_M, around_clearance=AROUND_CLEARANCE_M,
                         descent_speed=DESCENT_SPEED_MPS, swing_duration=SWING_DURATION_S,
                         collapse_distance=0.003, around_radius=0.017,
                         max_swing_speed=MAX_SWING_SPEED_MPS)
    walker = ProbeWalk(config)
    controller = LegController()
    traj = ComTraj(go2)
    command = walker.update(go2, 0.0, np.zeros((4, 3)))
    traj.generate_probe_traj(go2, command, MPC_DT, HORIZON_STEPS)
    mpc = CentroidalMPC(go2, traj, state_weights=MPC_STATE_WEIGHTS)
    forces_plan = np.zeros(12)
    tau = np.zeros(12)
    last_phase = None
    last_goal = sim.data.mocap_pos[goal_id, :2].copy()
    next_render = 0.0
    last_retry_print = -10.0
    frozen_error = None
    wall_start = time.perf_counter()
    sim_step = ctrl_step = 0
    print(f"Probe target {config.force_world} N; leg order {' -> '.join(LEGS)}")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
    log_context = args.log.open("w", newline="") if args.log else nullcontext(None)
    viewer_context = nullcontext(None) if args.headless else mujoco.viewer.launch_passive(sim.model, sim.data)
    with log_context as logfile, viewer_context as viewer:
        writer = csv.writer(logfile) if logfile else None
        if writer:
            writer.writerow(["time", "state", "leg", "iteration", "com_x", "com_y", "com_z",
                             "margin", "probe_fx", "probe_fy", "probe_fz", "foot_displacement",
                             "max_torque_ratio", "goal_distance", "reason"])
        if viewer:
            viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = sim.base_bid
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -25, 120
        while (viewer is None or viewer.is_running()) and (frozen_error is not None or args.duration <= 0 or sim.data.time < args.duration):
            if frozen_error is not None:
                if viewer is None:
                    break
                # Simulation time is frozen, so render using wall time. Keep
                # camera/GUI interaction alive without running any controller
                # update or mj_step call. Close the window to exit.
                viewer.sync()
                time.sleep(1 / 60)
                continue
            try:
                t = float(sim.data.time)
                if viewer and t >= next_render:
                    viewer.sync()
                    next_render += 1/60
                sim.data.mocap_pos[goal_id, 2] = 0.1
                if sim_step % round(CONTROL_DT/SIM_DT) == 0:
                    sim.update_pin_with_mujoco(go2)
                    measured = estimate_contact_forces(go2, sim.get_joint_torques())
                    goal = sim.data.mocap_pos[goal_id, :2].copy()
                    if np.linalg.norm(goal-last_goal) > 0.1 and walker.state == "BLOCKED":
                        walker.reset_blocked()
                    if walker.state != "BLOCKED":
                        last_goal = goal.copy()
                    delta, dyaw = step_toward_goal(go2, goal)
                    # Let the four-contact stance settle before starting a cycle.
                    if t < 1.0:
                        delta, dyaw = np.zeros(2), 0.0
                    command = walker.update(go2, t, measured, delta, dyaw)
                    if walker.state in ("BLOCKED", "FAULT_AIR"):
                        raise RuntimeError(f"{walker.state}: {walker.reason}")
                    phase = (walker.state, walker.active, walker.point_index if hasattr(walker, "point_index") else 0)
                    changed = phase != last_phase
                    if changed:
                        print(f"t={t:6.2f}  {walker.state:12s} {LEGS[walker.active]}  "
                              f"cycle={walker.iterations}  "
                              f"goal_dist={np.linalg.norm(goal-go2.pos_com_world[:2]):.3f}m  {walker.reason}")
                    if changed or ctrl_step % round(MPC_DT/CONTROL_DT) == 0:
                        traj.generate_probe_traj(go2, command, MPC_DT, HORIZON_STEPS)
                        # The MPC retries numerical iteration limits internally.
                        # An unresolved solve freezes this exact frame through
                        # the outer exception handler, before any physics step.
                        solution = mpc.solve_QP(go2, traj, probing=command)
                        if mpc.last_solve_retried and (changed or t-last_retry_print >= 1.0):
                            print(f"t={t:6.2f} MPC retry converged; continuing {walker.state}")
                            last_retry_print = t
                        forces_plan = solution["x"].full().reshape(-1)[12*traj.N:12*traj.N+12]
                    raw = np.concatenate([controller.compute_probe_torque(
                        leg, go2, command, forces_plan[3*i:3*i+3]).tau for i, leg in enumerate(LEGS)])
                    tau = np.clip(raw, -TAU_LIMITS, TAU_LIMITS)
                    if writer:
                        i = walker.active
                        margin = np.min(command.support_b-command.support_A@go2.pos_com_world[:2]) if command.support_A is not None else float("nan")
                        displacement = np.linalg.norm(go2.get_single_foot_state_in_world(LEGS[i])[0]-walker.contact_position) if walker.state == "PROBE" else 0.
                        writer.writerow([t, walker.state, LEGS[i], walker.iterations,
                                         *go2.pos_com_world, margin, *measured[i], displacement,
                                         np.max(np.abs(raw)/TAU_LIMITS), np.linalg.norm(goal-go2.pos_com_world[:2]), walker.reason])
                    last_phase = phase
                    ctrl_step += 1
                mj.mj_step1(sim.model, sim.data)
                sim.set_joint_torque(tau)
                mj.mj_step2(sim.model, sim.data)
                sim_step += 1
                if viewer:
                    delay = wall_start + sim.data.time / 6.0 - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
            except Exception as error:
                failing_state = walker.state
                frozen_error = f"{type(error).__name__}: {error}"
                walker.state = "FROZEN"
                walker.reason = frozen_error
                print(f"\nSIMULATION FROZEN at t={float(sim.data.time):.3f}s "
                      f"phase={failing_state} leg={LEGS[walker.active]} "
                      f"cycle={walker.iterations}")
                print(frozen_error)
                if logfile:
                    writer.writerow([float(sim.data.time), "FROZEN", LEGS[walker.active],
                                     walker.iterations, *go2.pos_com_world,
                                     float("nan"), float("nan"), float("nan"), float("nan"),
                                     float("nan"), float("nan"),
                                     np.linalg.norm(sim.data.mocap_pos[goal_id, :2]-go2.pos_com_world[:2]),
                                     frozen_error])
                    logfile.flush()
                if viewer is None:
                    print("Headless run stopped at the failure state.")
                    break
                print("Physics paused. Inspect the robot with the camera; close the viewer to exit.")
    print(f"Completed {walker.iterations} four-leg cycles; final state: {walker.state}")
    print(f"MPC bounded retries: {mpc.retry_count}")


if __name__ == "__main__":
    main()
