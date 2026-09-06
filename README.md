to make go2-convex-mpc work, you need to 

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ./go2-convex-mpc/
pip install mujoco pin scipy casadi
