import numpy as np
import pytest

from gym_pybullet_drones.envs import CtrlAviary
from gym_pybullet_drones.utils.enums import Physics


@pytest.mark.parametrize("offset", [0., 0.1])
def test_downwash_at_zero_width(offset):
    """At zero wake width, only the drone directly below feels the peak force."""
    dz = 0.6875  # 0.16 * dz - 0.11 == 0 for the default CF2X
    env = CtrlAviary(num_drones=2, physics=Physics.PYB_DW,
                     initial_xyzs=np.array([[0, 0, 1.], [offset, 0, 1. + dz]]))
    try:
        env.reset()
        with np.errstate(divide="raise", invalid="raise"):
            obs, *_ = env.step(np.full((2, 4), env.HOVER_RPM))
        assert np.isfinite(obs).all()
        alpha = env.DW_COEFF_1 * (env.PROP_RADIUS / (4 * dz))**2
        expected_vz = -alpha * env.PYB_TIMESTEP / env.M if offset == 0 else 0.
        np.testing.assert_allclose(env.vel[:, 2], [expected_vz, 0.], atol=1e-8)
    finally:
        env.close()
