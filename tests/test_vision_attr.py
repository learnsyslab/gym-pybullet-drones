from unittest.mock import patch

import numpy as np
import pybullet as p
import pytest
from gym_pybullet_drones.envs import CtrlAviary, HoverAviary, VelocityAviary
from gym_pybullet_drones.utils.enums import ActionType, ObservationType


@pytest.mark.parametrize("env_cls", [CtrlAviary, VelocityAviary])
def test_vision_attributes(env_cls):
    env = env_cls(vision_attributes=True)
    env.reset()
    rgb, dep, seg = env._getDroneImages(0)
    assert rgb.shape == (48, 64, 4)
    assert dep.shape == (48, 64)
    env.close()


@pytest.mark.parametrize("env_cls", [CtrlAviary, VelocityAviary])
def test_get_images_without_vision_raises(env_cls):
    env = env_cls()  # vision_attributes=False
    env.reset()
    with pytest.raises(ValueError):
        env._getDroneImages(0)
    env.close()


def test_onboard_camera_aspect():
    env = CtrlAviary(vision_attributes=True, initial_xyzs=np.array([[0, 0, 1]]))
    env.reset()
    env.IMG_RES = np.array([640, 480])
    shape = p.createVisualShape(p.GEOM_SPHERE, radius=0.2, physicsClientId=env.CLIENT)
    sphere = p.createMultiBody(baseVisualShapeIndex=shape, basePosition=[1, 0, 1 + env.L],
                               physicsClientId=env.CLIENT)
    _, _, seg = env._getDroneImages(0)
    rows, cols = np.nonzero(seg == sphere)
    # A sphere straight ahead of the camera projects to a circle
    assert abs(np.ptp(cols) - np.ptp(rows)) <= 3
    env.close()


def test_onboard_frames_of_each_episode_are_kept(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path) # HoverAviary records into ./results
    env = HoverAviary(obs=ObservationType.RGB, ctrl_freq=24, record=True)
    for steps in [5, 2]:
        env.reset()
        for _ in range(steps):
            env.step(np.zeros((1, 4)))
    env.close()
    assert len(list(tmp_path.glob("results/*/drone_0/*.png"))) == 7


@pytest.mark.parametrize("multiagent", [False, True])
def test_learn_rgb_observations(multiagent):
    from gym_pybullet_drones.examples.learn import _env_config

    env_cls, kwargs = _env_config(multiagent, ObservationType.RGB)
    env = env_cls(**kwargs)
    try:
        assert env.CTRL_FREQ == env.IMG_FRAME_PER_SEC == 24
        initial, _ = env.reset()
        with patch.object(env, "_getDroneImages", wraps=env._getDroneImages) as capture:
            for step in (1, 2):
                following, *_ = env.step(env.action_space.sample())
                assert capture.call_count == step * env.NUM_DRONES
        for obs in (initial, following):
            assert obs.shape == (2 if multiagent else 1, 48, 64, 4)
            assert obs.dtype == np.uint8
            assert env.observation_space.contains(obs)
    finally:
        env.close()

    with pytest.raises(ValueError, match="incompatible with the desired video capture"):
        env_cls(**dict(kwargs, ctrl_freq=30))


@pytest.mark.parametrize("multiagent", [False, True])
def test_learn_kin_default_frequency(multiagent):
    from gym_pybullet_drones.examples.learn import _env_config

    env_cls, kwargs = _env_config(multiagent, ObservationType.KIN)
    env = env_cls(**kwargs)
    try:
        assert env.CTRL_FREQ == 30
    finally:
        env.close()


@pytest.mark.parametrize("multiagent, act, target_30hz", [
    (False, ActionType.ONE_D_RPM, 474.),
    (True, ActionType.ONE_D_RPM, 949.5),
    (False, ActionType.RPM, 467.),
    (True, ActionType.RPM, 920.),
])
def test_learn_reward_threshold(multiagent, act, target_30hz):
    from gym_pybullet_drones.examples.learn import _target_reward

    assert _target_reward(multiagent, act, 30) == target_30hz
    target = _target_reward(multiagent, act, 24)
    assert target == pytest.approx(target_30hz * 24 / 30)
    # Eight seconds of perfect hover earn two points per drone per step.
    assert target <= 8 * 24 * 2 * (2 if multiagent else 1)
