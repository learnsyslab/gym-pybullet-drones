import numpy as np
import pybullet as p
import pytest

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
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


def _hover_rpms(yaws):
    """RPMs of a drone at rest on its target, whose yaw follows `yaws` at 240 Hz."""
    ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)
    return [ctrl.computeControl(control_timestep=1/240,
                                cur_pos=np.zeros(3),
                                cur_quat=np.array(p.getQuaternionFromEuler([0, 0, yaw])),
                                cur_vel=np.zeros(3),
                                cur_ang_vel=np.zeros(3),
                                target_pos=np.zeros(3),
                                target_rpy=np.array([0, 0, yaw]))[0] for yaw in yaws]


def test_dsl_pid_first_call_has_no_yaw_rate():
    ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)
    hover_rpm = np.sqrt(ctrl.GRAVITY / (4 * ctrl.KF))
    np.testing.assert_allclose(_hover_rpms([0.1])[0], hover_rpm, atol=1)


def test_dsl_pid_yaw_rate_across_pi():
    """The same yaw step must give the same command at 0 and at +-pi."""
    np.testing.assert_allclose(_hover_rpms([np.pi - 0.001, -np.pi + 0.001]),
                               _hover_rpms([-0.001, 0.001]), atol=1)


def test_dsl_pid_yaw_error_is_wrapped():
    ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)
    _, _, yaw_e = ctrl.computeControl(control_timestep=1/240,
                                      cur_pos=np.zeros(3),
                                      cur_quat=np.array(p.getQuaternionFromEuler([0, 0, -np.pi + 0.05])),
                                      cur_vel=np.zeros(3),
                                      cur_ang_vel=np.zeros(3),
                                      target_pos=np.zeros(3),
                                      target_rpy=np.array([0, 0, np.pi]))
    assert yaw_e == pytest.approx(-0.05)
