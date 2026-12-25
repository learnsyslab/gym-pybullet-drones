import pytest

from gym_pybullet_drones.envs import HoverAviary


@pytest.mark.parametrize("ctrl_freq", [30, 48])
def test_recorded_frame_rate(ctrl_freq, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # frames are written to ./results
    env = HoverAviary(record=True, ctrl_freq=ctrl_freq)
    env.reset()
    for _ in range(ctrl_freq):  # 1 simulated second
        env.step(env.action_space.sample() * 0)
    env.close()
    # 24 fps, as assumed by assets/ffmpeg_png2mp4.sh
    assert len(list(tmp_path.glob("results/recording_*/frame_*.png"))) == 24
