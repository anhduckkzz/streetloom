"""The Gymnasium interface. The mixed sensor test uses the GPU."""
import warnings
import numpy as np, pytest
gymnasium = pytest.importorskip('gymnasium', minversion='1.1')
from gymnasium.utils.env_checker import check_env
from gymnasium.vector import AutoresetMode
import streetloom, streetloom.gym
from streetloom.gym import DriveEnv, VectorEnv

K = dict(vehicles=20, pedestrians=20)
def same(a, b): return all(np.array_equal(a[k], b[k]) for k in a)

def test_checker_is_content():
    env = DriveEnv(**K)
    with warnings.catch_warnings():
        warnings.simplefilter("error"); warnings.filterwarnings("ignore", message=".*(infinity|render mode|Box observation space|not within|alternative).*"); check_env(env, skip_render_check=True)
    env.close()

def test_make_and_make_vec():
    e = gymnasium.make("streetloom/Drive-v0", max_steps=30, **K); o, _ = e.reset(seed=3); assert e.observation_space.contains(o); n = 0; cut = False
    while not cut: o, r, term, cut, info = e.step(np.zeros(2, np.float32)); n += 1; assert not term
    assert n == 30; e.close()
    v = gymnasium.make_vec("streetloom/Drive-v0", num_envs=3, **K); o, _ = v.reset(seed=3); assert v.observation_space.contains(o); assert v.metadata["autoreset_mode"] == AutoresetMode.NEXT_STEP; v.close()

def test_worlds_do_not_depend_on_their_neighbours():
    v = VectorEnv(3, **K); a, _ = v.reset(seed=[5, 6, 7]); act = np.float32([[.5, .1]] * 3); a1 = v.step(act)[0]; one = DriveEnv(**K); b, _ = one.reset(seed=6); b1 = one.step(act[0])[0]
    assert same({k: x[1] for k, x in a.items()}, b) and same({k: x[1] for k, x in a1.items()}, b1); assert not same(v.reset(seed=8)[0], a); assert same(v.reset(seed=5)[0], a); v.close(); one.close()

def test_unseeded_resets_differ():
    e = DriveEnv(**K); a = e.reset(seed=1)[0]; b = e.reset()[0]; assert not same(a, b); assert same(e.reset(seed=1)[0], a) and same(e.reset()[0], b); e.close()

@pytest.mark.parametrize("mode", list(AutoresetMode))
def test_autoreset(mode):
    """Full throttle to the side: every world soon leaves the road. All modes must see the same episodes."""
    v = VectorEnv(4, autoreset_mode=mode, **K); first, _ = v.reset(seed=2); act = np.float32([[1, .6]] * 4); ends = 0; fresh = np.zeros(4, bool)
    for _ in range(300):
        o, r, term, cut, info = v.step(act); done = term | cut
        if mode == AutoresetMode.NEXT_STEP: assert (r[fresh] == 0).all() and not done[fresh].any() and not info["flags"][fresh].any(); assert (o["ego"][fresh, 11] == 0).all(); fresh = done
        elif mode == AutoresetMode.SAME_STEP and done.any(): assert (info["_final_obs"] == done).all(); f = info["final_obs"]; assert np.array_equal(f["ego"][done, 3], info["final_info"]["speed"][done]); assert not np.array_equal(f["ego"][done], o["ego"][done]); assert np.array_equal(f["ego"][~done], o["ego"][~done])
        elif mode == AutoresetMode.DISABLED and done.any(): before = o; o, _ = v.reset(options={"reset_mask": done}); assert np.array_equal(before["ego"][~done], o["ego"][~done])
        ends += int(done.sum())
    assert ends > 8; v.close()

def test_observations_may_be_kept():
    v = VectorEnv(2, **K); a, _ = v.reset(seed=1); keep = {k: x.copy() for k, x in a.items()}
    for _ in range(5): v.step(np.zeros((2, 2), np.float32))
    assert same(a, keep); v.close()

def test_bad_arguments():
    with pytest.raises(ValueError): VectorEnv(2, render_mode="rgb_array")
    with pytest.raises(TypeError): VectorEnv(2, auto_reset=True)
    v = VectorEnv(2, **K)
    with pytest.raises(ValueError): v.reset(seed=[1, 2, 3])
    v.close()

def test_mixed_sensor_spaces_and_copy():
    """Mixed resolutions and multiple scanners require a ray-query capable GPU."""
    e = DriveEnv(cameras=[dict(width=160, height=96), dict(width=128, height=72)],
                 outputs=streetloom.IMAGES, lidar=[dict(beams=2, steps=32), dict(beams=4, steps=32)],
                 radar="front", render_mode="rgb_array", **K)
    try:
        first, _ = e.reset(seed=3)
        assert e.observation_space.contains(first)
        assert e.render().shape == (96, 160, 3)
        saved = first["rgb"][1].copy()
        second = e.step(np.zeros(2, np.float32))[0]
        assert e.observation_space.contains(second)
        assert np.array_equal(saved, first["rgb"][1])
    finally:
        e.close()

def test_wrong_actions_say_what_is_wrong():
    e = streetloom.make(worlds=3, cameras=None, device="cpu", **K); e.reset(seed=1)
    for bad in ([1, 2, 3], np.zeros((1, 3, 2)), 0.5, np.zeros((2, 2))):
        with pytest.raises(ValueError, match=r"\(3, 2\)"): e.step(bad)
    for x in (np.nan, np.inf):
        with pytest.raises(ValueError, match=r"worlds \[1\]"): e.step([[0, 0], [x, 0], [0, 0]])
    assert e.steps.max() == 0; e.step([.1, 0]); e.step(np.zeros((1, 2))); e.step(np.zeros((3, 2))); e.step([[0, 0], [np.nan, np.nan], [0, 0]]); assert e.steps.max() == 4; e.close()
    v = VectorEnv(3, **K); v.reset(seed=1); one = DriveEnv(**K); one.reset(seed=1)      # a network that has diverged must not be driven by the built-in driver
    with pytest.raises(ValueError, match="diverged"): v.step(np.float32([[0, 0], [0, 0], [np.nan, np.nan]]))
    with pytest.raises(ValueError, match="diverged"): one.step(np.float32([np.nan, np.nan]))
    v.close(); one.close()
