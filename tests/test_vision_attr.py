import numpy as np
import pybullet as p
import pytest
from gym_pybullet_drones.envs import CtrlAviary, HoverAviary, VelocityAviary
from gym_pybullet_drones.utils.enums import ObservationType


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
    monkeypatch.chdir(tmp_path)  # HoverAviary records into ./results
    env = HoverAviary(obs=ObservationType.RGB, ctrl_freq=24, record=True)
    for steps in [5, 2]:
        env.reset()
        for _ in range(steps):
            env.step(np.zeros((1, 4)))
    env.close()
    counts = [len(list(d.glob("*.png"))) for d in tmp_path.glob("results/*/drone_0")]
    # reset() saves frame 0 and each step overwrites or adds one frame
    assert sorted(c for c in counts if c > 1) == [2, 5]
