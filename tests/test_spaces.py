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


def test_action_buffer_copies_actions():
    """Overwriting the action array after step() must not change the action history."""
    env = HoverAviary()
    env.reset(seed=0)
    action = np.zeros((1, 4))
    env.step(action)
    action[:] = 1
    obs, *_ = env.step(action)
    assert obs[0, -8:].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]  # previous action, last action
    env.close()
