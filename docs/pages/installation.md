title: Installation
description: One build and one download. No separate engine and no display server.

::: steps
### Build and install the package

Streetloom is not on PyPI yet, so build it once from source. You need [Rust](https://rustup.rs).

```bash
git clone https://github.com/anhduckkzz/streetloom
cd streetloom
cargo build --release --locked
pip install .
```

The package then contains the simulator itself. It runs on Windows and Linux on x86-64, needs Python 3.8 or newer and brings numpy and Pillow with it.

### Download the city

```bash
streetloom download city
```

This fetches 1.33 GB of houses, cars, people and surfaces once, checks them, and keeps them in a folder of your user account. If the connection breaks, the same command goes on where it stopped.

### Check that everything works

```bash
streetloom doctor
```

`doctor` renders a small picture, tries ray tracing and PyTorch, and says in plain words what is missing.

```text
streetloom 0.2.0, Python 3.13.18, Linux x86_64
  ok    library          .../streetloom/libstreetloom.so
  ok    city data        /root/.cache/streetloom/city.lsp
  ok    rendering        Tesla T4, first picture after 3.1 s, ...
  ok    ray tracing      voxels, LiDAR
```
:::

## What you need

| | |
|---|---|
| GPU | one that supports Vulkan mesh shaders: NVIDIA Turing (GTX 16, RTX 20, T4) or newer. Tried on an RTX 4060 Laptop and a Tesla T4 |
| Video memory | 0.5 GB for a single camera, 0.7 GB for six |
| Driver | an ordinary NVIDIA driver. On Linux no Vulkan packages are needed: without a loader Streetloom talks to the driver directly |
| System | 64-bit Windows 10 or 11, or Linux with glibc 2.17 or newer |
| Screen | none |

::: note
AMD and Intel cards with mesh shaders may work, but nobody has tried them yet. Without a GPU you can still use the simulation itself: `cameras=None` gives the [vector observations](observations) and needs no graphics at all.
:::

## Optional parts

Run these in the folder `streetloom` that you cloned.

| Command | Adds |
|---|---|
| `pip install ".[gym]"` | [Gymnasium](reinforcement-learning) environments |
| `pip install ".[mcp]"` | the [MCP server](mcp), Python 3.10 or newer |
| `pip install ".[video]"` | videos, with PyAV |
| `pip install ".[config]"` | YAML files, and TOML before Python 3.11 |
| `pip install ".[all]"` | all of these |

PyTorch is needed for `device="cuda"` and for [neural rendering](neural-rendering). It is not installed for you, because the right build depends on your card: follow [pytorch.org](https://pytorch.org/get-started/locally/). The packages for ONNX, TensorRT and OpenVINO are listed under [model formats](model-formats).

## Where files are kept

| Variable | Meaning |
|---|---|
| `STREETLOOM_HOME` | the folder for downloads. Unless set: `%LOCALAPPDATA%\streetloom` on Windows, `~/.cache/streetloom` elsewhere |
| `STREETLOOM_PACK` | the path of a `city.lsp` that lies somewhere else, such as a shared disk |
| `STREETLOOM_LIB` | another build of the library, for work on the engine |
| `STREETLOOM_PLUGINS` | [plugin](plugins) modules to load, separated by commas |
| `STREETLOOM_DATA` | the folder in which the [MCP server](mcp) writes datasets |
| `STREETLOOM_TOKEN` | the token of the [server](remote) |

## Working on the source

The shaders are compiled already; only if you change them do you also need the Vulkan SDK. Install with `pip install -e ".[all]"`, so that changes to the Python files count at once.

A source checkout finds its own library in `target/release`. To make a wheel, run `pip wheel . --no-deps`.
