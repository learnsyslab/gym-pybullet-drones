import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from gym_pybullet_drones.envs import HoverAviary, MultiHoverAviary
from gym_pybullet_drones.utils.enums import ActionType, ObservationType

# check_env() warns about the unbounded (±inf) KIN observation space, which is intended
pytestmark = pytest.mark.filterwarnings("ignore:.*Box observation space (minimum|maximum) value is")

ACTION_TYPES = [ActionType.RPM, ActionType.PID, ActionType.VEL,
                ActionType.ONE_D_RPM, ActionType.ONE_D_PID]


@pytest.mark.parametrize("act", ACTION_TYPES)
def test_hover_kin_passes_check_env(act):
    """Observations returned by reset()/step() must lie in the declared
    float32 observation space (Gymnasium and SB3 env checkers)."""
    env = HoverAviary(obs=ObservationType.KIN, act=act)
    check_env(env, skip_render_check=True)
    env.close()


@pytest.mark.parametrize("act", [ActionType.RPM, ActionType.PID])
def test_multihover_kin_passes_check_env(act):
    env = MultiHoverAviary(num_drones=2, obs=ObservationType.KIN, act=act)
    check_env(env, skip_render_check=True)
    env.close()


def test_hover_all_obs_passes_check_env():
    # ctrl_freq=24 keeps the 24 FPS image capture a multiple of the control step
    env = HoverAviary(obs=ObservationType.ALL, act=ActionType.RPM, ctrl_freq=24)
    check_env(env, skip_render_check=True)
    env.close()


def test_kin_obs_dtype_is_float32():
    env = HoverAviary()
    obs, _ = env.reset(seed=0)
    assert obs.dtype == env.observation_space.dtype
    obs, *_ = env.step(env.action_space.sample())
    assert obs.dtype == env.observation_space.dtype
    env.close()


@pytest.mark.parametrize("act", [ActionType.RPM, ActionType.PID])
def test_reset_clears_action_buffer(act):
    """Actions from a previous episode must not appear in the first
    observation of the next one."""
    env = HoverAviary(act=act)
    obs_fresh, _ = env.reset(seed=0)
    for _ in range(10):
        env.step(env.action_space.high)
    obs_again, _ = env.reset(seed=0)
    assert (obs_fresh == obs_again).all()
    env.close()


@pytest.mark.parametrize("act", ACTION_TYPES)
@pytest.mark.parametrize("obs", [ObservationType.KIN, ObservationType.ALL])
@pytest.mark.parametrize("env_cls, kwargs", [(HoverAviary, {}),
                                             (MultiHoverAviary, {"num_drones": 2})])
def test_action_history_survives_reused_input(env_cls, kwargs, obs, act):
    env = env_cls(obs=obs, act=act, ctrl_freq=24, **kwargs)
    try:
        env.reset(seed=0)
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        pattern = np.linspace(-0.3, 0.3, action.size).reshape(action.shape)
        history = np.zeros((env.NUM_DRONES, env.ACTION_BUFFER_SIZE, action.shape[1]),
                           dtype=action.dtype)
        for step_index in range(env.ACTION_BUFFER_SIZE + 2):
            action[:] = pattern + 0.2 * (step_index % 3)
            history = np.roll(history, -1, axis=1)
            history[:, -1, :] = action
            observation, *_ = env.step(action)
            kin = observation if obs == ObservationType.KIN else observation["kin"]
            np.testing.assert_array_equal(kin[:, 12:].reshape(history.shape), history)
            np.testing.assert_array_equal(action, history[:, -1, :])
    finally:
        env.close()
