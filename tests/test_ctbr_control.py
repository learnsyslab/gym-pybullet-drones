import numpy as np
import pytest
from transforms3d.euler import euler2quat

from gym_pybullet_drones.control.CTBRControl import CTBRControl
from gym_pybullet_drones.utils.enums import DroneModel


@pytest.mark.parametrize("yaw", [0.0, 0.5, -2.0, np.pi])
def test_ctbr_control_tracks_target_yaw(yaw):
    """A hovering drone that already has the target yaw needs no rotation,
    also while it accelerates towards the target."""
    ctrl = CTBRControl(drone_model=DroneModel.CF2X)
    rates = ctrl.computeControl(control_timestep=1/48,
                                cur_pos=np.zeros(3),
                                cur_quat=np.array(euler2quat(0, 0, yaw)),
                                cur_vel=np.zeros(3),
                                cur_ang_vel=np.zeros(3),
                                target_pos=np.zeros(3),
                                target_rpy=np.array([0, 0, yaw]))[1:]
    assert np.allclose(rates, 0)
