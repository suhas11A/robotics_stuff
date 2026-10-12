import math
import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np

from convex_mpc.go2_robot_data import PinGo2Model
from convex_mpc.mujoco_model import MuJoCo_GO2_Model
from convex_mpc.com_trajectory import ComTraj
from convex_mpc.centroidal_mpc import CentroidalMPC
from convex_mpc.leg_controller import LegController
from convex_mpc.gait import Gait


# ============================================================
# NAVIGATION SETTINGS
# ============================================================

GOAL_TOLERANCE = 0.25

# Turn -> walk when within 5 degrees
TURN_TO_WALK = math.radians(5)

# If walking and heading drifts beyond 12 degrees,
# stop and turn again
WALK_TO_TURN = math.radians(12)

# Working forward controller from ex02
FORWARD_SPEED = 0.60

# Rotation controller.
# ex04 demonstrates up to 4 rad/s; we use much less.
MAX_YAW_RATE = 1.5
MIN_YAW_RATE = 0.45
YAW_KP = 2.5

BODY_HEIGHT = 0.27


# ============================================================
# MPC / SIM SETTINGS
# ============================================================

GAIT_HZ = 3.0
GAIT_DUTY = 0.6
GAIT_T = 1.0 / GAIT_HZ

SIM_HZ = 1000
SIM_DT = 1.0 / SIM_HZ

CTRL_HZ = 200
CTRL_DT = 1.0 / CTRL_HZ

CTRL_DECIM = SIM_HZ // CTRL_HZ

MPC_DT = GAIT_T / 16.0
MPC_HZ = 1.0 / MPC_DT
STEPS_PER_MPC = max(
    1,
    int(CTRL_HZ // MPC_HZ),
)

RENDER_HZ = 60.0
RENDER_DT = 1.0 / RENDER_HZ


# ============================================================
# GO2 TORQUE LIMITS
# ============================================================

HIP_LIM = 23.7
THIGH_LIM = 23.7
CALF_LIM = 45.43

SAFETY = 0.9

TAU_LIM = SAFETY * np.array([
    HIP_LIM, THIGH_LIM, CALF_LIM,   # FL
    HIP_LIM, THIGH_LIM, CALF_LIM,   # FR
    HIP_LIM, THIGH_LIM, CALF_LIM,   # RL
    HIP_LIM, THIGH_LIM, CALF_LIM,   # RR
])


LEG_SLICE = {
    "FL": slice(0, 3),
    "FR": slice(3, 6),
    "RL": slice(6, 9),
    "RR": slice(9, 12),
}


# ============================================================
# CREATE A SCENE WITH A DRAGGABLE RED GOAL
# ============================================================

def make_goal_scene():

    repo = Path(__file__).resolve().parent

    source = (
        repo
        / "models"
        / "MJCF"
        / "go2"
        / "scene_planks.xml"
    )

    destination = (
        repo
        / "models"
        / "MJCF"
        / "go2"
        / "scene_goal.xml"
    )

    text = source.read_text()

    # Add goal only if original scene doesn't already contain it.
    if 'name="goal"' not in text:

        goal_xml = """
    <body name="goal" mocap="true" pos="0 0 0.10">
        <geom
            name="goal_geom"
            type="sphere"
            size="0.10"
            rgba="1 0 0 1"
            contype="0"
            conaffinity="0"
        />
    </body>
"""

        if "</worldbody>" not in text:
            raise RuntimeError(
                "Could not find </worldbody> in scene.xml"
            )

        text = text.replace(
            "</worldbody>",
            goal_xml + "\n</worldbody>",
            1,
        )

    destination.write_text(text)

    return destination


# ============================================================
# ANGLE HELPERS
# ============================================================

def wrap_angle(a):
    """
    Return angle in [-pi, pi].
    """

    return math.atan2(
        math.sin(a),
        math.cos(a),
    )


def quaternion_to_yaw(q):
    """
    MuJoCo quaternion:
        [w, x, y, z]
    """

    w, x, y, z = q

    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


# ============================================================
# NAVIGATION STATE MACHINE
# ============================================================

def navigation_command(
    mode,
    robot_x,
    robot_y,
    robot_yaw,
    goal_x,
    goal_y,
):

    dx = goal_x - robot_x
    dy = goal_y - robot_y

    distance = math.hypot(
        dx,
        dy,
    )

    # --------------------------------------------------------
    # Reached target
    # --------------------------------------------------------

    if distance < GOAL_TOLERANCE:

        return (
            "STOP",
            0.0,     # vx
            0.0,     # yaw rate
            distance,
            0.0,
        )

    desired_yaw = math.atan2(
        dy,
        dx,
    )

    heading_error = wrap_angle(
        desired_yaw - robot_yaw
    )


    # ========================================================
    # STATE TRANSITIONS
    # ========================================================

    if mode == "WALK":

        # Walking means WALK STRAIGHT ONLY.
        #
        # If we're no longer sufficiently aligned:
        # STOP walking and return to turning.

        if abs(heading_error) > WALK_TO_TURN:

            mode = "TURN"

    else:

        # STOP or TURN

        if abs(heading_error) <= TURN_TO_WALK:

            mode = "WALK"

        else:

            mode = "TURN"


    # ========================================================
    # TURN IN PLACE
    # ========================================================

    if mode == "TURN":

        # atan2/wrap means sign automatically selects
        # shortest left/right direction.

        yaw_mag = YAW_KP * abs(
            heading_error
        )

        yaw_mag = np.clip(
            yaw_mag,
            MIN_YAW_RATE,
            MAX_YAW_RATE,
        )

        yaw_rate = (
            math.copysign(
                yaw_mag,
                heading_error,
            )
        )

        return (
            mode,
            0.0,       # NO FORWARD MOVEMENT
            yaw_rate,
            distance,
            heading_error,
        )


    # ========================================================
    # WALK STRAIGHT
    # ========================================================

    if mode == "WALK":

        # Absolutely no yaw command here.
        #
        # This is exactly what you asked:
        # face ball first, THEN walk straight.

        return (
            mode,
            FORWARD_SPEED,
            0.0,
            distance,
            heading_error,
        )


    # STOP
    return (
        "STOP",
        0.0,
        0.0,
        distance,
        heading_error,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    # ========================================================
    # CREATE GOAL SCENE
    # ========================================================

    goal_scene = make_goal_scene()

    print()
    print("Using scene:")
    print(goal_scene)
    print()


    # ========================================================
    # CONTROLLER OBJECTS
    # ========================================================

    go2 = PinGo2Model()

    mujoco_go2 = MuJoCo_GO2_Model()

    # The class normally loads scene.xml.
    # Replace it with our scene_goal.xml.

    mujoco_go2.model = mj.MjModel.from_xml_path(
        str(goal_scene)
    )

    mujoco_go2.data = mj.MjData(
        mujoco_go2.model
    )

    mujoco_go2.base_bid = mj.mj_name2id(
        mujoco_go2.model,
        mj.mjtObj.mjOBJ_BODY,
        "base_link",
    )


    leg_controller = LegController()

    traj = ComTraj(go2)

    gait = Gait(
        GAIT_HZ,
        GAIT_DUTY,
    )


    # ========================================================
    # INITIAL ROBOT POSE
    # ========================================================

    q_init = (
        go2
        .current_config
        .get_q()
    )

    # Start at origin
    q_init[0] = -2.0
    q_init[1] = 0.0

    mujoco_go2.update_with_q_pin(
        q_init
    )

    mujoco_go2.model.opt.timestep = (
        SIM_DT
    )


    # ========================================================
    # FIND GOAL MOCAP BODY
    # ========================================================

    goal_body_id = mj.mj_name2id(
        mujoco_go2.model,
        mj.mjtObj.mjOBJ_BODY,
        "goal",
    )

    if goal_body_id < 0:

        raise RuntimeError(
            "Goal body not found."
        )


    goal_mocap_id = (
        mujoco_go2
        .model
        .body_mocapid[
            goal_body_id
        ]
    )

    if goal_mocap_id < 0:

        raise RuntimeError(
            "Goal body is not a mocap body."
        )


    # ========================================================
    # INITIALIZE BALL AT ROBOT
    # ========================================================

    mujoco_go2.data.mocap_pos[
        goal_mocap_id
    ] = np.array([
        q_init[0],
        q_init[1],
        0.10,
    ])

    mujoco_go2.data.mocap_quat[
        goal_mocap_id
    ] = np.array([
        1.0,
        0.0,
        0.0,
        0.0,
    ])

    mj.mj_forward(
        mujoco_go2.model,
        mujoco_go2.data,
    )


    # ========================================================
    # INITIAL MPC TRAJECTORY
    # ========================================================

    mujoco_go2.update_pin_with_mujoco(
        go2
    )

    traj.generate_traj(
        go2,
        gait,
        0.0,

        0.0,          # vx
        0.0,          # vy
        BODY_HEIGHT,
        0.0,          # yaw rate

        time_step=MPC_DT,
    )

    mpc = CentroidalMPC(
        go2,
        traj,
    )

    # Safe initial force plan
    U_opt = np.zeros(
        (
            12,
            traj.N,
        ),
        dtype=float,
    )


    # ========================================================
    # STATE
    # ========================================================

    mode = "STOP"

    previous_mode = None

    ctrl_i = 0

    tau_hold = np.zeros(
        12,
        dtype=float,
    )

    sim_step = 0

    last_print_t = -10.0

    next_render_t = 0.0


    print(
        "================================="
    )

    print(
        "     GO2 DRAGGABLE GOAL"
    )

    print(
        "================================="
    )

    print()

    print(
        "Drag the red ball somewhere."
    )

    print()

    print(
        "TURN -> WALK STRAIGHT -> STOP"
    )

    print()


    # ========================================================
    # LIVE VIEWER
    # ========================================================

    with mujoco.viewer.launch_passive(
        mujoco_go2.model,
        mujoco_go2.data,
    ) as viewer:

        # Camera follows Go2

        viewer.cam.type = (
            mj.mjtCamera.mjCAMERA_TRACKING
        )

        viewer.cam.trackbodyid = (
            mujoco_go2.base_bid
        )

        viewer.cam.distance = 3.0
        viewer.cam.elevation = -25
        viewer.cam.azimuth = 120


        wall_start = time.perf_counter()

        sim_start = float(
            mujoco_go2.data.time
        )


        # ====================================================
        # MAIN LOOP
        # ====================================================

        while viewer.is_running():

            time_now = float(
                mujoco_go2.data.time
            )


            # =================================================
            # RENDER + RECEIVE BALL MOUSE MOVEMENT
            # =================================================

            if time_now >= next_render_t:

                viewer.sync()

                next_render_t += (
                    RENDER_DT
                )


            # Force red ball to remain on ground
            mujoco_go2.data.mocap_pos[
                goal_mocap_id,
                2
            ] = 0.10


            # =================================================
            # CONTROL @ 200 Hz
            # =================================================

            if (
                sim_step
                % CTRL_DECIM
            ) == 0:

                # ---------------------------------------------
                # Update Pinocchio using actual MuJoCo state
                # ---------------------------------------------

                mujoco_go2.update_pin_with_mujoco(
                    go2
                )


                # ---------------------------------------------
                # Robot pose
                # ---------------------------------------------

                robot_x = float(
                    mujoco_go2.data.qpos[0]
                )

                robot_y = float(
                    mujoco_go2.data.qpos[1]
                )

                robot_yaw = quaternion_to_yaw(
                    mujoco_go2.data.qpos[
                        3:7
                    ]
                )


                # ---------------------------------------------
                # Goal
                # ---------------------------------------------

                goal_x = float(
                    mujoco_go2.data.mocap_pos[
                        goal_mocap_id,
                        0
                    ]
                )

                goal_y = float(
                    mujoco_go2.data.mocap_pos[
                        goal_mocap_id,
                        1
                    ]
                )


                # ---------------------------------------------
                # TURN / WALK / STOP
                # ---------------------------------------------

                (
                    mode,
                    x_vel_cmd,
                    yaw_rate_cmd,
                    distance,
                    heading_error,
                ) = navigation_command(
                    mode,
                    robot_x,
                    robot_y,
                    robot_yaw,
                    goal_x,
                    goal_y,
                )


                # Print immediately on state transition

                if mode != previous_mode:

                    print()

                    print(
                        f"{previous_mode}"
                        f" -> {mode}"
                    )

                    previous_mode = mode


                # ---------------------------------------------
                # MPC update
                # ---------------------------------------------

                if (
                    ctrl_i
                    % STEPS_PER_MPC
                ) == 0:

                    traj.generate_traj(
                        go2,
                        gait,
                        time_now,

                        x_vel_cmd,
                        0.0,             # no sideways
                        BODY_HEIGHT,
                        yaw_rate_cmd,

                        time_step=MPC_DT,
                    )


                    sol = mpc.solve_QP(
                        go2,
                        traj,
                        False,
                    )


                    N = traj.N

                    w_opt = (
                        sol["x"]
                        .full()
                        .flatten()
                    )


                    U_opt = (
                        w_opt[
                            12 * N :
                        ]
                        .reshape(
                            (
                                12,
                                N,
                            ),
                            order="F",
                        )
                    )


                # ---------------------------------------------
                # First MPC contact forces
                # ---------------------------------------------

                force_world = (
                    U_opt[:, 0]
                )


                # ---------------------------------------------
                # Leg controller
                # ---------------------------------------------

                tau_raw = np.zeros(
                    12
                )


                for leg in [
                    "FL",
                    "FR",
                    "RL",
                    "RR",
                ]:

                    sl = LEG_SLICE[
                        leg
                    ]


                    output = (
                        leg_controller
                        .compute_leg_torque(
                            leg,
                            go2,
                            gait,
                            force_world[
                                sl
                            ],
                            time_now,
                        )
                    )


                    tau_raw[
                        sl
                    ] = output.tau


                # ---------------------------------------------
                # Torque limits
                # ---------------------------------------------

                tau_hold = np.clip(
                    tau_raw,
                    -TAU_LIM,
                    TAU_LIM,
                )


                ctrl_i += 1


                # ---------------------------------------------
                # Debug
                # ---------------------------------------------

                if (
                    time_now
                    - last_print_t
                    >= 0.5
                ):

                    print(
                        f"{mode:5s}  "
                        f"dist={distance:5.2f} m  "
                        f"err="
                        f"{math.degrees(heading_error):+6.1f}°  "
                        f"vx={x_vel_cmd:+.2f}  "
                        f"yaw={yaw_rate_cmd:+.2f}"
                    )

                    last_print_t = (
                        time_now
                    )


            # =================================================
            # MUJOCO PHYSICS @ 1000 Hz
            # =================================================

            mj.mj_step1(
                mujoco_go2.model,
                mujoco_go2.data,
            )


            mujoco_go2.set_joint_torque(
                tau_hold
            )


            mj.mj_step2(
                mujoco_go2.model,
                mujoco_go2.data,
            )


            sim_step += 1


            # =================================================
            # REAL-TIME PACING
            # =================================================

            target_wall = (
                wall_start
                + (
                    float(
                        mujoco_go2.data.time
                    )
                    - sim_start
                )
            )

            sleep_time = (
                target_wall
                - time.perf_counter()
            )

            if sleep_time > 0:

                time.sleep(
                    sleep_time
                )


if __name__ == "__main__":
    main()
