title: Troubleshooting
description: What the messages mean and what to do about them. Start with streetloom doctor.

```bash
streetloom doctor
```

It checks one thing after the other. The first line marked `MISS` is the one to repair.

## The library is not there

You installed from source without building it, or on a system without a ready-made package, such as macOS or ARM. Run `cargo build --release --locked` in the source folder, or set `STREETLOOM_LIB` to a library you built elsewhere.

## The city data is not there

Run `streetloom download city`. Behind a proxy set `HTTPS_PROXY`. On a computer without internet, copy the five files `city.lsp`, `city.lsp.1`, `city.lsp.2`, `city.lsp.3` and `detail.lsp` into one folder and set `STREETLOOM_PACK` to the first of them.

## No GPU with mesh shaders

Update the driver first. Mesh shaders need an NVIDIA card of the Turing generation or newer. In a container, set `NVIDIA_DRIVER_CAPABILITIES=all`: with the usual `compute,utility` the graphics part of the driver is missing. On Colab and Kaggle choose a GPU runtime; the P100 on Kaggle is too old.

Without such a card, `cameras=None` still works.

## Voxels say that ray tracing is missing

`voxels` needs a GPU with ray queries. All cards that have mesh shaders so far also have these, with a current driver.

## Not enough video memory

Things that help, the most effective first:

1. Leave out outputs that you do not use: `outputs=("rgb",)`.
2. Make pictures smaller, or use fewer worlds.
3. `shadow_resolution=1024`, or `shadows=False` for tiny pictures.
4. Give a limit with `vram_budget=600`. Making the environment then fails at once with a clear message instead of later.

## Pictures change after I stored them

They are views on memory that the next step writes to. Copy what you keep: `obs["rgb"].copy()` on the CPU, `.clone()` on the GPU.

## Python crashes when I read an old picture

With `device="cpu"` a picture points into the simulator. After `env.close()`, or when nothing refers to `env` any more, that memory is gone. Keep `env` alive or copy first.

## A result differs between two machines

Drives are the same everywhere for the same version, seed and actions. Pictures are the same bit for bit only on the same GPU and driver, since cards round differently.

## PyTorch cannot take the pictures

`device="cuda"` needs a build of PyTorch with CUDA: `torch.cuda.is_available()` must be true. Otherwise use `device="cpu"` and move the arrays yourself.

## Report a problem

Open an issue on [GitHub](https://github.com/anhduckkzz/streetloom/issues) with the output of `streetloom doctor` and the shortest program that shows the problem. A [recording](recording) of the drive helps a lot.
