import numpy as np
import pytest

from gym_pybullet_drones.envs import HoverAviary, VelocityAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel


@pytest.mark.parametrize("drone_model", [DroneModel.CF2X, DroneModel.CF2P])
def test_velocity_aviary_controller_matches_drone_model(drone_model):
    """The integrated PID controllers must use the mixer of the simulated
    drone; a CF2X mixer on a CF2P drone flips it over."""
    env = VelocityAviary(drone_model=drone_model,
                         initial_xyzs=np.array([[0, 0, 1.0]]))
    assert all(ctrl.DRONE_MODEL == drone_model for ctrl in env.ctrl)
    env.reset(seed=0)
    for _ in range(env.CTRL_FREQ):
        env.step(np.array([[1.0, 0, 0, 1.0]]))
    state = env._getDroneStateVector(0)
    assert state[0] > 0.1
    assert abs(state[2] - 1.0) < 0.1
    assert np.all(np.abs(state[7:9]) < 0.2)
    env.close()


@pytest.mark.parametrize("act", [ActionType.PID, ActionType.VEL, ActionType.ONE_D_PID])
@pytest.mark.parametrize("drone_model", [DroneModel.CF2X, DroneModel.CF2P])
def test_rl_aviary_controller_matches_drone_model(drone_model, act):
    env = HoverAviary(drone_model=drone_model, act=act)
    assert all(ctrl.DRONE_MODEL == drone_model for ctrl in env.ctrl)
    env.close()
