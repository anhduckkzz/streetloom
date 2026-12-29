title: Quickstart
description: A picture, a drive, a policy, a dangerous situation and a dataset, each in a few lines.

This assumes that `streetloom doctor` is content. If not, see [Installation](installation).

## See something

Without any code:

```bash
streetloom render street.jpg --map region --weather sunset
streetloom render drive.mp4 --scenario cyclist_falls --seconds 8
```

![The six cameras of the "surround" setting.](surround.webp)

## Drive

```python
import streetloom

env = streetloom.make(map="region", cameras="front", width=640, height=360, device="cpu")
obs = env.reset(seed=1)

for _ in range(20):
    obs, reward, terminated, truncated, info = env.step()        # no action: the built-in driver drives

for _ in range(20):
    obs, reward, terminated, truncated, info = env.step([[0.3, 0.05]])   # throttle, steering, both -1 to 1

print(obs["ego"][0, 3], "m/s", obs["rgb"].shape)
env.close()
```

Every array starts with the world, then the camera: `obs["rgb"]` is `(1, 1, 360, 640, 3)` here.

## Set up something dangerous

A scenario is a function that is called whenever a world starts. Many are [ready-made](scenarios), and your own is a few lines:

```python
def van_and_child(world, rng):
    van = world.car(ahead=30, speed=0, kind="van")
    child = world.person(world.point(33, -3), who="child")
    world.when(lambda w: w.ego.seconds_away < 0 or van.ahead < 18, lambda: child.walk(2.5, world.point(20, 6)))

env = streetloom.make(scenario=van_and_child, cameras="front", width=640, height=360, device="cpu")
env.reset(seed=3)
for _ in range(60): obs, reward, terminated, *_ = env.step()
env.close()
```

## Train on it

```python
import gymnasium, streetloom.gym

env = gymnasium.make_vec("streetloom/Drive-v0", num_envs=16)     # vectors only: runs without a GPU
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

[Reinforcement learning](reinforcement-learning) goes on from here, with pictures on the GPU and a complete PPO example.

## Collect data

```bash
streetloom dataset make out --map region --frames 200 --formats coco,yolo --scenario all --weather random
streetloom dataset find out --class person --nearer 15
```

## Let an assistant do it

```bash
pip install ".[mcp]"    # in the folder you cloned
claude mcp add streetloom -- streetloom mcp
```

Then ask: "Start the region map in the rain, put a stopped bus 40 metres ahead, drive for five seconds and show me what the camera sees." More in [MCP](mcp).
