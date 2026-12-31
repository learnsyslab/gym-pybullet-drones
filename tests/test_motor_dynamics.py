import numpy as np
import pytest

from gym_pybullet_drones.envs import CtrlAviary, HoverAviary, MultiHoverAviary
from gym_pybullet_drones.utils.enums import Physics

PYB_FREQ = 240
TAU = 0.072


def _hover_action(env, scale=1.):
    return np.full((env.NUM_DRONES, 4), scale * env.HOVER_RPM)


def _run(env, actions):
    env.reset()
    rpms = []
    for action in actions:
        env.step(action)
        rpms.append(env.motor_rpm.copy())
    return np.array(rpms)


@pytest.mark.parametrize("physics", [Physics.PYB, Physics.DYN, Physics.PYB_GND_DRAG_DW])
def test_no_motor_model_applies_commands_instantly(physics):
    env = CtrlAviary(physics=physics, pyb_freq=PYB_FREQ, ctrl_freq=PYB_FREQ)
    action = _hover_action(env)
    rpms = _run(env, [action] * 3)
    np.testing.assert_array_equal(rpms[0], action)
    env.close()


@pytest.mark.parametrize("physics", [Physics.PYB, Physics.DYN])
def test_first_order_step_response(physics):
    env = CtrlAviary(physics=physics, pyb_freq=PYB_FREQ, ctrl_freq=PYB_FREQ, motor_time_constant=TAU)
    action = _hover_action(env)
    rpms = _run(env, [action] * 48)
    k = np.arange(1, 49)
    expected = env.HOVER_RPM * (1 - np.exp(-k / PYB_FREQ / TAU))
    np.testing.assert_allclose(rpms[:, 0, :], np.tile(expected[:, None], (1, 4)), rtol=1e-9)
    #### After one time constant, the motors reach ~63% of the command
    assert abs(rpms[int(TAU * PYB_FREQ) - 1, 0, 0] / env.HOVER_RPM - (1 - np.exp(-1))) < 0.01
    env.close()


def test_first_order_lag_with_aggregate_physics_steps():
    #### 8 physics steps per control step: the lag runs at the physics rate
    env = CtrlAviary(pyb_freq=PYB_FREQ, ctrl_freq=30, motor_time_constant=TAU)
    action = _hover_action(env)
    rpms = _run(env, [action] * 3)
    k = 8 * np.arange(1, 4)
    expected = env.HOVER_RPM * (1 - np.exp(-k / PYB_FREQ / TAU))
    np.testing.assert_allclose(rpms[:, 0, 0], expected, rtol=1e-9)
    env.close()


def test_motor_delay():
    delay = 0.05  # 12 physics steps at 240 Hz
    env = CtrlAviary(pyb_freq=PYB_FREQ, ctrl_freq=PYB_FREQ, motor_delay=delay)
    assert env.MOTOR_DELAY_STEPS == 12
    low, high = _hover_action(env, 0.5), _hover_action(env)
    rpms = _run(env, [low] * 20 + [high] * 20)
    np.testing.assert_array_equal(rpms[:12], 0.)
    np.testing.assert_array_equal(rpms[12:32], np.tile(low, (20, 1, 1)))
    np.testing.assert_array_equal(rpms[32:], np.tile(high, (8, 1, 1)))
    env.close()


def test_motor_delay_and_lag():
    env = CtrlAviary(pyb_freq=PYB_FREQ, ctrl_freq=PYB_FREQ, motor_time_constant=TAU, motor_delay=0.05)
    action = _hover_action(env)
    rpms = _run(env, [action] * 24)
    np.testing.assert_array_equal(rpms[:12], 0.)
    k = np.arange(1, 13)
    np.testing.assert_allclose(rpms[12:, 0, 0], env.HOVER_RPM * (1 - np.exp(-k / PYB_FREQ / TAU)), rtol=1e-9)
    env.close()


def test_reset_clears_motor_state():
    env = CtrlAviary(pyb_freq=PYB_FREQ, ctrl_freq=PYB_FREQ, motor_time_constant=TAU, motor_delay=0.05)
    action = _hover_action(env)
    first = _run(env, [action] * 30)
    second = _run(env, [action] * 30)
    np.testing.assert_array_equal(first, second)
    env.close()


def test_independent_motor_states_per_drone():
    env = CtrlAviary(num_drones=2, pyb_freq=PYB_FREQ, ctrl_freq=PYB_FREQ, motor_time_constant=TAU)
    action = _hover_action(env)
    action[1, :] *= 0.5
    action[0, 2] = 0.
    rpms = _run(env, [action] * 10)
    alpha = 1 - np.exp(-10 / PYB_FREQ / TAU)
    np.testing.assert_allclose(rpms[-1], alpha * action, rtol=1e-9)
    env.close()


def test_lag_slows_the_climb():
    #### With slower motors, the same full-thrust command lifts the drone less in 0.25 s
    heights = []
    for tau in (0., TAU):
        env = CtrlAviary(initial_xyzs=np.array([[0., 0., 1.]]), pyb_freq=PYB_FREQ, ctrl_freq=PYB_FREQ,
                         motor_time_constant=tau)
        env.reset()
        action = np.full((1, 4), env.MAX_RPM)
        for _ in range(60):
            obs, _, _, _, _ = env.step(action)
        heights.append(obs[0, 2])
        env.close()
    assert heights[1] < heights[0]


def test_rl_aviaries_forward_motor_parameters():
    for env_cls in (HoverAviary, MultiHoverAviary):
        env = env_cls(motor_time_constant=TAU, motor_delay=0.05)
        assert env.MOTOR_TIME_CONSTANT == TAU
        assert env.MOTOR_DELAY_STEPS == 12
        env.reset()
        env.step(env.action_space.sample())
        env.close()


@pytest.mark.parametrize("kwargs", [{"motor_time_constant": -0.01}, {"motor_delay": -0.01}])
def test_negative_motor_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        CtrlAviary(**kwargs)
