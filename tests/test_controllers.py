import numpy as np
import pytest

from gym_pybullet_drones.control.MRACControl import MRACControl
from gym_pybullet_drones.envs import CtrlAviary, HoverAviary, VelocityAviary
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


@pytest.mark.parametrize("start_yaw, target_yaw", [(np.pi/2, np.pi/2), (-2.0, -2.0), (3.1, -3.1)])
@pytest.mark.parametrize("drone_model", [DroneModel.CF2X, DroneModel.CF2P])
def test_mrac_control_reaches_target_at_nonzero_yaw(drone_model, start_yaw, target_yaw):
    env = CtrlAviary(drone_model=drone_model,
                     initial_xyzs=np.array([[0, 0, 1.0]]),
                     initial_rpys=np.array([[0, 0, start_yaw]]),
                     ctrl_freq=120)
    ctrl = MRACControl(drone_model=drone_model)
    obs, _ = env.reset(seed=0)
    target_pos = np.array([0.3, 0, 1.0])
    action = np.zeros((1, 4))
    for _ in range(8 * env.CTRL_FREQ):
        obs = env.step(action)[0]
        action[0], _, _ = ctrl.computeControlFromState(env.CTRL_TIMESTEP, obs[0], target_pos,
                                                       target_rpy=np.array([0, 0, target_yaw]))
    np.testing.assert_allclose(obs[0, 0:3], target_pos, atol=0.05)
    assert abs(obs[0, 9] - target_yaw) < 0.05
    env.close()
