import matplotlib.pyplot as plt
import numpy as np

from gym_pybullet_drones.utils.Logger import Logger


def test_pwm_plot_preserves_logged_rpm(tmp_path, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    logger = Logger(logging_freq_hz=10, output_folder=str(tmp_path), num_drones=2)
    state = np.zeros(20)
    state[16:] = [9000, 10000, 11000, 12000]
    for drone in range(2):
        logger.log(drone, 0., state)
    original = logger.states.copy()

    with plt.rc_context():
        logger.plot(pwm=True)
        fig = plt.gcf()
        try:
            np.testing.assert_array_equal(logger.states, original)
            for motor in range(4):
                axis = next(ax for ax in fig.axes if ax.get_ylabel() == f"PWM{motor}")
                expected = (state[16 + motor] - 4070.3) / 0.2685
                np.testing.assert_allclose(axis.lines[1].get_ydata(), expected)
        finally:
            plt.close(fig)
