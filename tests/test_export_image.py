import warnings

import numpy as np
import pytest
from PIL import Image

from gym_pybullet_drones.envs import CtrlAviary
from gym_pybullet_drones.utils.enums import ImageType


@pytest.fixture
def env():
    env = CtrlAviary()
    yield env
    env.close()


def _export(env, tmp_path, img_type, img):
    env._exportImage(img_type=img_type, img_input=img, path=str(tmp_path), frame_num=0)
    return np.array(Image.open(tmp_path / "frame_0.png"))


@pytest.mark.parametrize("rgb,expected", [((255, 255, 255), 255),
                                          ((0, 0, 255), 85),
                                          ((30, 60, 90), 60)])
def test_bw_averages_all_three_channels(env, tmp_path, rgb, expected):
    img = np.zeros((4, 6, 4), dtype=np.uint8)
    img[..., :3] = rgb
    img[..., 3] = 255
    out = _export(env, tmp_path, ImageType.BW, img)
    assert out.shape == (4, 6)
    assert (out == expected).all()


@pytest.mark.parametrize("img_type", [ImageType.DEP, ImageType.SEG])
def test_uniform_depth_and_seg_do_not_divide_by_zero(env, tmp_path, img_type):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "invalid value encountered" RuntimeWarning
        out = _export(env, tmp_path, img_type, np.ones((48, 64)))
    assert out.shape == (48, 64)
    assert (out == 0).all()


@pytest.mark.parametrize("img_type", [ImageType.DEP, ImageType.SEG])
def test_depth_and_seg_are_rescaled_to_full_range(env, tmp_path, img_type):
    img = np.linspace(0.2, 0.9, 48 * 64).reshape(48, 64)
    out = _export(env, tmp_path, img_type, img)
    assert out.min() == 0 and out.max() == 255
