title: Reinforcement learning
description: Many worlds at once, Gymnasium environments, rewards, and tensors that never leave the GPU.

## Gymnasium

```bash
pip install ".[gym]"    # in the folder you cloned
```

```python
import gymnasium, streetloom.gym

env = gymnasium.make("streetloom/Drive-v0")                       # one world, vectors only
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()

envs = gymnasium.make_vec("streetloom/Drive-v0", num_envs=64)     # 64 worlds in one simulator
obs, info = envs.reset(seed=0)
envs.close()
```

Every setting of [`make`](settings) can be passed on: `gymnasium.make("streetloom/Drive-v0", cameras="front", width=128, height=72, outputs=("rgb",))`.

`VectorEnv` steps all worlds in one call. Do not wrap it in processes: one simulator with 64 worlds is far cheaper than 64 simulators.

| `autoreset_mode` | What happens to a finished world |
|---|---|
| `NextStep` | starts again on the following step, whose action it ignores. Gymnasium's default |
| `SameStep` | starts again at once; the last observation is in `info["final_obs"]` |
| `Disabled` | you call `reset(options={"reset_mask": mask})` |

## Pictures on the GPU

```python notest
from streetloom.gym import VectorEnv

env = VectorEnv(64, cameras="front", width=128, height=72, outputs=("rgb",), device="cuda")
obs, info = env.reset(seed=0)
obs["rgb"].device                        # cuda:0, a tensor of its own that you may keep
```

`copy=False` hands out the simulator's own memory, which the next step overwrites. It saves a copy when you process pictures at once.

## Reward

The default is metres of progress along the route, less 0.05 for each metre beside the middle of the lane, 20 for a crash and 5 for a red light. The default does not know the speed limit, so an agent learns to speed. `reward="lawful"` takes off twice what was gained above the limit. `"progress"` and `"comfort"` are other choices, and so is a function:

```python
import numpy as np, streetloom

def reward(ego, flags):
    """`ego`: (worlds, 15), see streetloom.EGO. `flags`: what happened, one number for each world."""
    crash = (flags & (streetloom.HIT_VEHICLE | streetloom.HIT_PERSON | streetloom.HIT_STATIC | streetloom.OFF_ROAD)) != 0
    too_fast = np.maximum(ego[:, 3] - ego[:, 8], 0)
    return ego[:, 11] - 0.1 * too_fast - 20.0 * crash

env = streetloom.make(worlds=8, reward=reward, cameras=None, device="cpu")
env.reset(seed=0); env.step(); env.close()
```

## A complete example

`examples/train_ppo.py` learns to drive from vectors with PPO in one file of plain PyTorch, then compares itself with the hand-written driver of `examples/drive.py`, on seeds that training never saw.

```bash
python examples/train_ppo.py
python examples/train_ppo.py --eval policy.pt
```

## Advice

- Start with vectors and `tyres=False`, then switch on tyres, then pictures.
- Small pictures without shadows are fastest: 64 worlds of 128 x 72 take 23 ms on an RTX 4060 Laptop.
- Add `scenario="all"` once normal traffic works. Rare situations then come at every start.
- Keep separate seeds for evaluation: episodes are exactly repeatable, so a comparison is fair.
