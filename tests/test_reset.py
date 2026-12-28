import numpy as np
import pytest

from gym_pybullet_drones.envs import HoverAviary, VelocityAviary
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
