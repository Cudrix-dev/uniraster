# Radeon 890M SplitSpace profiling and ABBA results

Baseline `6b2fbc7`, optimized `e981a81`. Linux, gfx1150, HIP 7.0, PyTorch
2.9.1+git8907517, FP16 RGB-D, one camera per environment. See the
[setup](rocm.md) and [per-round measurements](rocm-abba.csv).

## GPU traces

These are mean kernel durations in ms from rocprofv3, sorted by dispatch ID,
discarding the cache build and six warmups per case. Each mean covers ten
dispatches. The raster kernel also handles background reconstruction and
compositing. Removing dynamic geometry from the same view isolates a
light-field-only workload. The time difference is an estimate because
kernel specialization, occupancy and GPU clocks also change.

| Workload | Prepare | Project | Bin | Raster or fused | Final raster or fused |
| --- | ---: | ---: | ---: | ---: | ---: |
| Light fixed | 0.004 | 0.029 | 0.056 | 2.718 | 2.177 |
| Light one | 0.014 | 0.033 | 0.074 | 9.614 | 8.288 |
| Light multi | 0.017 | 0.037 | 0.128 | 25.598 | 23.008 |
| Light static | 0.016 | — | — | 24.969 | 21.906 |
| Light zero | 0.013 | 0.039 | 0.015 | 10.985 | 3.541 |

Light uses 92 triangles, 1024 environments and 128×128 pixels. Multi-probe
rendering remains expensive with no geometry, so background reconstruction
was the first target. At the intermediate revision `b975b2a`, adding 64
cylinders (8284 total triangles, 256 environments) gave 5.745 ms for the
static view versus 19.550 ms for the fused multi-probe kernel. Projection
and binning took another 1.317 and 2.071 ms. This motivated the last three
raster optimizations. The final light multi kernel used 13,824 bytes of LDS
and reported Scratch_Size 16 versus 9,216 and 0 initially. Larger batches
trade local memory for fewer barriers. No bandwidth or occupancy counters
were measured.

## Paired measurements

The following comparison uses unprofiled wall time including Python dispatch
and synchronization at each block boundary. Each ABBA block warms up twice.
A and B share the same process, poses and scene. Each row reports the median of
the round means for each build, then throughput based on B. Gain is the
median of paired (A1+A2)/(B1+B2) ratios minus one, so it can differ from
the ratio of the displayed medians. The system was not clock locked.

| Scene | Path | A ms | B ms | B images/s | Gain |
| --- | --- | ---: | ---: | ---: | ---: |
| light | fixed | 2.729 | 2.251 | 454987 | +21.25% |
| light | one | 9.806 | 8.279 | 123681 | +18.24% |
| light | multi | 26.197 | 23.307 | 43935 | +12.45% |
| light | static | 22.222 | 19.503 | 52505 | +13.94% |
| light | zero | 9.860 | 3.265 | 313587 | +201.94% |
| dense | fixed | 16.280 | 14.207 | 18020 | +14.19% |
| dense | one | 16.799 | 9.603 | 26659 | +74.94% |
| dense | multi | 20.947 | 16.911 | 15138 | +23.95% |
| tilt | fixed | 0.572 | 0.472 | 541851 | +21.01% |
| tilt | one | 2.841 | 2.447 | 104619 | +16.29% |
| tilt | multi | 7.020 | 6.109 | 41909 | +15.17% |
| tilt | static | 6.879 | 6.015 | 42563 | +14.27% |
| tilt | zero | 2.606 | 1.023 | 250191 | +153.20% |

Light and dense use five rounds, respectively 10 and 8 renders per block.
Tilt uses 256 environments, 127×127 pixels, three rounds of 10 and a rotated
camera. The camera offsets and body states vary across environments but are
repeated across steps. These are synthetic rendering workloads without physics
or training. Fixed uses a cached background. One and multi use one and 16
probes. Static uses 16 probes without dynamic geometry. Zero is the special
case of one probe exactly at the optical center.

A full frame batch was compared before timing each pair. All components
matched except tilt/zero, where 0.00155% of components differed, maximum
depth delta 0.001953125 m and zero RGB delta. The direct sample at the
probe center avoids iterative reprojection and its rounding. Other scenes
and hardware can give different errors.

## Individual comparisons

Each row compares one change to the previous retained version. The CSV
records the candidate commit or light/dense/tilt for the cumulative runs.
The first six changes used the light scene. The last three also used dense.
For a9f3219 the additional 64-environment run was essentially neutral.

| Commit | Change | Representative paired throughput gain |
| --- | --- | --- |
| 36cb558 | 32-bit intra-probe texel offsets | multi +6.98% |
| a9f3219 | 4096 target workgroups for fixed dynamic tiles | fixed +18.09% |
| d2102ba | single-probe specialization | one +3.02% |
| f1ef59f | direct coincident sampling | zero 2.61× |
| 2c00b2a | common reciprocal before face selection | multi +2.17% |
| b975b2a | uchar4 reads, one extra byte per probe texel | multi +1.92% |
| 8611cd3 | combined edge rejection | dense fixed +7.20% |
| c92a346 | 128 triangles per shared batch | dense fixed +7.93% |
| e981a81 | conservative inverse-depth rejection | dense one +55.71%, dense multi +11.72% |

For the 16-probe 192×192 demo the extra padding costs 3.375 MiB shared
across environments. Capsule files remain RGB8. Each HIP probe is limited
to 2^32 texels. Small gains are hardware-specific and may be within noise.

## Rejected experiments

- One workgroup per camera removed duplicate probe searches at 1024 cameras
  but reduced multi throughput by 1.5%. Increasing the target to 65536
  reduced it by 8.8%. A separate search kernel was not implemented.
- Disabling loop unrolling, checking convergence more often, altering launch
  bounds, reusing depth neighbors and pre-offsetting depth pointers did not
  give consistent gains. Using
  64 triangles per chunk hurt multi throughput. The 128 variant did better.
- Three instead of five iterations caused 11.69 m maximum depth error.
  Branchless face mapping and paired depth loads also showed large outliers.
- A HIP texture atlas with two columns of faces gained 0.51% on multi and lost
  0.31% on one, with maximum RGB delta 0.001465. The original tall layout
  failed allocation. The retained manual filter was faster with aligned RGB.
- Dynamic-first background skipping requires a conservative visibility bound.
  Only the per-triangle depth bound was enabled. The pixel tile is still 16×16.
  No reduced-precision depth storage, automatic tuning service or output
  format changes were introduced.

## Reproduction

Run from the optimized working tree with the same HIP SDK and a ROCm PyTorch
build. Generate the capsule once before profiling. The shared objects below
are trusted local builds. Use the latest harness to handle both RGB layouts.

```bash
python scripts/benchmarks/profile_hip.py --cases fixed --iters 1
for rev in 6b2fbc7 e981a81; do
  git show "$rev:src/uniraster/_csrc/splitspace_kernels.hip" > "$rev.hip"
  hipcc -std=c++17 -O3 -fPIC -shared --offload-arch=gfx1150 -I src/uniraster/_csrc "$rev.hip" -o "$rev.so"
done
rocprofv3 --kernel-trace --output-format csv -d trace -- python scripts/benchmarks/profile_hip.py
python scripts/benchmarks/profile_hip.py --libs 6b2fbc7.so e981a81.so --rounds 5
python scripts/benchmarks/profile_hip.py --libs 6b2fbc7.so e981a81.so --dense --envs 256 --cases fixed one multi --rounds 5 --iters 8
python scripts/benchmarks/profile_hip.py --libs 6b2fbc7.so e981a81.so --tilt --envs 256 --size 127
```
