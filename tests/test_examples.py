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
