# SplitSpace on Linux AMD GPUs

See the [GPU profile and paired optimization results](rocm-profiling.md) for the latest measurements.

Use a ROCm build of PyTorch with native support for the GPU and a matching HIP SDK.
Verify that a GPU tensor operation works before building. Device discovery alone
can succeed even when PyTorch lacks code for the target GPU.

```bash
python -c 'import torch; print(torch.version.hip, torch.cuda.get_device_properties(0)); print(torch.ones(1, device="cuda"))'
hipcc --version
python -m pip install .
uniraster info
uniraster compile --device cuda:0
uniraster smoke-test --num-envs 64
```

Use the usual `backend="splitspace", device="cuda:0"` with the UniSim factory.
PyTorch exposes HIP streams and tensors through its CUDA API. UniRaster checks
`torch.version.hip` before looking for NVIDIA binaries and compiles
[`splitspace_kernels.hip`](../src/uniraster/_csrc/splitspace_kernels.hip)
directly with hipcc for the selected gfx architecture. The HIP and CUDA
implementations share only the native ABI header, including the existing
`uniraster_cuda_*` entry point names. HIP builds and cache keys do not use
the CUDA source. Put hipcc on PATH or set
ROCM_PATH to the SDK root. The first build is cached under
`~/.cache/uniraster` or `UNIRASTER_CACHE_DIR`. Use `uniraster compile --force`
after changing the HIP toolchain.

The HIP implementation uses the existing global-memory probe sampler with
bilinear RGB filtering and depth discontinuity checks. It skips CUDA texture
allocation. Fixed cameras share precomputed RGB-D backgrounds. Both paths use
the same tiled triangle rasterizer and return FP16 tensors on the caller's stream.
OptiX remains NVIDIA-only.

## Radeon 890M measurements

Tested on Ryzen AI 9 HX PRO 370, Radeon 890M (gfx1150), Linux 6.14, Python
3.12.12, PyTorch 2.9.1+git8907517, HIP 7.0.51831-a3e329ad8 and unisim-core
2.11.1. The test container used the local rocm/vllm-dev image (ID 2ecfc5327f08)
with /dev/kfd and /dev/dri. No architecture override was required.

```bash
python scripts/benchmarks/benchmark_splitspace_batch.py --envs 1 64 256 1024 --iters 50
python scripts/benchmarks/benchmark_throughput.py --resolutions 64 128 --batch-sizes 64 256 1024 --iters 100
```

The tables below record the original shared-source baseline. After the HIP
source split, a repeat at 128×128 with 1,024 environments measured 419,530
images/s (2.441 ms per batch) for fixed cameras and 96,319 images/s (10.631 ms)
for mounted cameras using the first script.

The first script alternates two GPU pose tensors for a red box above a blue
plane. One camera per environment is either fixed or mounted on the box with a
single 128-pixel-face probe. It checks foreground/background colors and depths.
Each cell reports aggregate images/s and mean ms per batch from the median of
five synchronized 50-step runs after 15 warmup steps. Only the end of each run
is synchronized. Times include pose binding and rendering, excluding setup,
physics, policy inference and image readback.

| Resolution | Environments | Fixed images/s | Fixed ms | Mounted images/s | Mounted ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64×64 | 1 | 54,845 | 0.018 | 47,120 | 0.021 |
| 64×64 | 64 | 1,220,041 | 0.052 | 292,606 | 0.219 |
| 64×64 | 256 | 1,450,539 | 0.176 | 312,496 | 0.819 |
| 64×64 | 1024 | 1,485,374 | 0.689 | 357,569 | 2.864 |
| 128×128 | 1 | 22,624 | 0.044 | 34,662 | 0.029 |
| 128×128 | 64 | 411,550 | 0.156 | 103,342 | 0.619 |
| 128×128 | 256 | 433,601 | 0.590 | 94,882 | 2.698 |
| 128×128 | 1024 | 427,507 | 2.395 | 103,209 | 9.922 |

The second script runs the standalone sensor on the demo arena with 16 probes
(192 pixels per face), a box and a cylinder, using identical poses across
environments. It includes pose conversion and uses 15 warmups and one
synchronized 100-step run. Results depend on scene complexity and system load.

| Resolution | Environments | Images/s | ms per batch | Peak PyTorch GiB |
| --- | ---: | ---: | ---: | ---: |
| 64×64 | 64 | 68,207 | 0.938 | 0.10 |
| 64×64 | 256 | 109,848 | 2.330 | 0.11 |
| 64×64 | 1024 | 118,509 | 8.641 | 0.15 |
| 128×128 | 64 | 27,558 | 2.322 | 0.11 |
| 128×128 | 256 | 30,148 | 8.491 | 0.15 |
| 128×128 | 1024 | 36,709 | 27.895 | 0.30 |
