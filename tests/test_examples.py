import pytest

def test_pid():
    from gym_pybullet_drones.examples.pid import run
    run(gui=False, plot=False, output_folder='tmp')

def test_pid_velocity():
    from gym_pybullet_drones.examples.pid_velocity import run
    run(gui=False, plot=False, output_folder='tmp')

def test_downwash():
    from gym_pybullet_drones.examples.downwash import run
    run(gui=False, plot=False, output_folder='tmp')

def test_learn():
    from gym_pybullet_drones.examples.learn import run
    run(gui=False, plot=False, output_folder='tmp', local=False)

def test_pettingzoo_multiagent():
    from gym_pybullet_drones.examples.pettingzoo_multiagent import run
    run(gui=False, plot=False, output_folder='tmp', local=False)

def test_pid_record(tmp_path, monkeypatch):
    from gym_pybullet_drones.examples.pid import run
    monkeypatch.chdir(tmp_path)  # frames are written to ./results
    run(gui=False, plot=False, record_video=True, duration_sec=1, control_freq_hz=30, output_folder='tmp')
    assert len(list(tmp_path.glob("results/*/frame_*.png"))) == 24


@pytest.mark.parametrize("multiagent, act, allowed_loss", [
    (False, "one_d_rpm", 10.),
    (True, "one_d_rpm", 18.5),
    (False, "rpm", 17.),
    (True, "rpm", 48.),
])
def test_hover_reward_threshold(monkeypatch, tmp_path, multiagent, act, allowed_loss):
    from gym_pybullet_drones.examples import learn, pettingzoo_multiagent

    def check_threshold(self, callback, **kwargs):
        env = callback.eval_env.envs[0].unwrapped
        try:
            maximum = 2 * env.NUM_DRONES * env.EPISODE_LEN_SEC * env.CTRL_FREQ
            target = callback.callback_on_new_best.reward_threshold
            assert maximum - target == allowed_loss
            if multiagent and act == "one_d_rpm":
                assert pettingzoo_multiagent.TARGET_REWARD == target
        finally:
            callback.eval_env.close()
            self.get_env().close()
        raise StopIteration

    monkeypatch.setattr(learn, "DEFAULT_ACT", learn.ActionType(act))
    monkeypatch.setattr(learn.PPO, "learn", check_threshold)
    with pytest.raises(StopIteration):
        learn.run(multiagent=multiagent, output_folder=tmp_path, gui=False, plot=False)
