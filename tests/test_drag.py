import numpy as np
import pybullet as p

from gym_pybullet_drones.envs import CtrlAviary
from gym_pybullet_drones.utils.enums import Physics


def test_drag_uses_body_frame_velocity(monkeypatch):
    """The xy and z drag coefficients are body-frame quantities: a drone
    rolled by 90 degrees and moving along the world z-axis moves along its
    own y-axis, so the xy coefficient applies."""
    env = CtrlAviary(physics=Physics.PYB_DRAG,
                     initial_xyzs=np.array([[0, 0, 1.0]]),
                     initial_rpys=np.array([[np.pi/2, 0, 0]]))
    env.reset(seed=0)
    env.vel[0, :] = np.array([0, 0, 1.0])
    rpm = env.HOVER_RPM*np.ones(4)
    applied = []
    monkeypatch.setattr(p, "applyExternalForce",
                        lambda *args, forceObj, **kwargs: applied.append(np.array(forceObj)))
    env._drag(rpm, 0)
    env.close()
    expected = -env.DRAG_COEFF[1]*np.sum(2*np.pi*rpm/60)*np.array([0, 1.0, 0])
    assert len(applied) == 1
    assert np.allclose(applied[0], expected, rtol=1e-6, atol=1e-12)
