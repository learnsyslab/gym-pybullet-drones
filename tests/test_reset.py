import numpy as np
import pytest

from gym_pybullet_drones.envs import HoverAviary, MultiHoverAviary, VelocityAviary
from gym_pybullet_drones.utils.enums import ActionType


@pytest.mark.parametrize("env_cls, kwargs", [(HoverAviary, {"act": ActionType.PID}),
                                             (VelocityAviary, {})])
def test_reset_replays_episode(env_cls, kwargs):
    """The same seed and actions must replay the same episode: no PID
    controller state may carry over from the previous one."""
    env = env_cls(**kwargs)
    episodes = []
    for _ in range(2):
        obs, _ = env.reset(seed=0)
        episodes.append([obs] + [env.step(env.action_space.high)[0] for _ in range(10)])
    assert np.array_equal(episodes[0], episodes[1])
    env.close()


@pytest.mark.parametrize("env_cls", [HoverAviary, MultiHoverAviary])
@pytest.mark.parametrize("ctrl_freq", [30, 48])
def test_hover_time_limit(env_cls, ctrl_freq):
    env = env_cls(ctrl_freq=ctrl_freq)
    try:
        env.reset(seed=42)
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        steps = env.EPISODE_LEN_SEC * ctrl_freq
        for step in range(1, steps + 1):
            _, _, terminated, truncated, _ = env.step(action)
            assert not terminated
            assert truncated == (step == steps)
        assert env.step_counter == env.EPISODE_LEN_SEC * env.PYB_FREQ
    finally:
        env.close()
