from pathlib import Path

root = Path(__file__).resolve().parent
dst = root / "models/MJCF/go2/scene_planks.xml"

N = 20

PLANK_WIDTH = 0.35
PLANK_LENGTH = 2.0
PLANK_THICKNESS = 0.05

GAP = 0.01
SPACING = PLANK_WIDTH + GAP

planks = ""

for i in range(N):

    x = GAP + PLANK_WIDTH / 2 + i * SPACING

    planks += f"""
        <!-- support rod -->
        <geom
            name="rod_{i}"
            type="box"
            pos="{x} 0 -0.075"
            size="0.025 1.0 0.025"
            rgba="0.2 0.2 0.2 1"
            contype="0"
            conaffinity="0"
        />

        <!-- tipping plank -->
        <body
            name="plank_{i}"
            pos="{x} 0 -0.05"
        >

            <joint
                name="plank_hinge_{i}"
                type="hinge"
                axis="0 1 0"
                limited="true"
                range="-1.2 0"
                damping="0.01"
                frictionloss="0"
                armature="0"
            />

            <geom
                name="plank_geom_{i}"
                type="box"
                pos="0 0 0.025"
                size="{PLANK_WIDTH/2} {PLANK_LENGTH/2} {PLANK_THICKNESS/2}"
                mass="1.0"
                rgba="0.55 0.30 0.12 1"
                friction="1 0.005 0.0001"

                contype="2"
                conaffinity="1"
            />

        </body>
    """


total_length = N * SPACING

scene = f"""
<mujoco model="go2 plank scene">

    <include file="go2.xml"/>

    <worldbody>

        <light
            pos="3 0 5"
            dir="0 0 -1"
            directional="true"
        />

        <!-- START PLATFORM, top at z = 0 -->
        <geom
            name="start_platform"
            type="box"
            pos="-2 0 -0.10"
            size="2 1 0.10"
            rgba="0.35 0.35 0.35 1"
            friction="1 0.005 0.0001"
            contype="1"
            conaffinity="1"
        />

        {planks}

        <!-- END PLATFORM -->
        <geom
            name="end_platform"
            type="box"
            pos="{total_length + 2} 0 -0.10"
            size="2 1 0.10"
            rgba="0.35 0.35 0.35 1"
            friction="1 0.005 0.0001"
            contype="1"
            conaffinity="1"
        />

    </worldbody>

</mujoco>
"""

dst.write_text(scene)

print("Created:", dst)
