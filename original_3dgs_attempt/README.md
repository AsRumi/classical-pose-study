# Original attempt: 3D Gaussian Splatting on a free Colab T4

This folder holds the pipeline we built for the original *Ask Your Room* project: reproducing 3D Gaussian Splatting (official INRIA code) on Mip-NeRF 360 *room* and LERF *teatime*, as the foundation for language querying. It is kept as the record of that work; the results of the final project are in the repository root.

## What was built and verified

Values from the VERIFY blocks the scripts printed on Colab (also in [`../results/original_attempt.json`](../results/original_attempt.json)):

- **Environment** (`scripts/colab/setup_3dgs.sh`): Colab runtime 2026.07 on a Tesla T4 (15360 MiB), Python 3.12, PyTorch 2.11.0+cu128, nvcc 12.8, gcc 11.4.0, INRIA commit `54c035f`. The three CUDA extensions compiled in 175 s, 138 s and 118 s, were cached as wheels on Drive and reinstalled from the cache in later sessions. A rasterizer smoke test (`scripts/colab/smoke_rasterizer.py`) rendered 10,000 random Gaussians and back-propagated finite, non-zero gradients. Versions are pinned in `env/versions.lock` and `env/requirements-colab-3dgs.lock`.
- **Benchmark data** (`scripts/data/download_benchmarks.sh`, `scripts/data/check_benchmarks.py`): *room* 311/311 images registered (1557×1038), *counter* 240/240, *teatime* 177/177 (988×730), all PINHOLE cameras.
- **Training / evaluation / video pipeline** (`scripts/train/`): resumable training wrapper with Drive mirroring, checkpoint pruning, VRAM logging and an ETA probe; evaluation with the official `render.py` + `metrics.py` (LPIPS-VGG), split and image-size assertions, sanity flags against the paper's numbers; fly-through video along a Catmull-Rom/SLERP camera path. Protocol rules and the camera path are unit-tested (`tests/`).

## Where it stopped

Training on *room* was killed by the operating system (exit code 137) in both attempts during "Loading Training Cameras", when the images pass through system memory on their way to the GPU. The runtime reported 9 GB of free RAM at setup; GPU memory was not the limit (peak 4.99 GB). No training iteration completed. Possible fixes, not tried for lack of time: stream images from disk instead of loading them all up front, keep them as 8-bit tensors, or use a runtime with more system RAM.

## Running it on Colab

1. Open `colab/runner.ipynb` in Colab; set *Runtime → Change runtime type* to **T4 GPU**, runtime version **2026.07**.
2. Cell A mounts Drive, clones this repository and enters this folder; cell B builds or reinstalls the environment.
3. Cell C runs one step: `bash scripts/colab/run.sh <setup | download_benchmarks | train | eval | video | full> [scene]` (see `bash scripts/colab/run.sh --help`). Every step ends with a `=== VERIFY <step> ===` block.

## Layout

```
colab/runner.ipynb        three-cell Colab notebook (mount + pull, environment, one step)
configs/scenes.yaml       scene registry: data paths, image folders, split, iterations, reference numbers
env/                      pinned versions (Colab runtime, packages, INRIA commit)
scripts/colab/            environment setup, rasterizer smoke test, step dispatcher
scripts/data/             benchmark download and verification
scripts/train/            training wrapper, evaluation, split dump, sanity flags, fly-through video
scripts/common/           VERIFY helper, COLMAP binary reader, scene config reader
tests/                    unit tests (VERIFY round trip, COLMAP reader, protocol rules, camera path)
```
