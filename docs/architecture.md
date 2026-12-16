# Architecture

UniRaster splits every frame into the part of the world that never moves and the part that does.

1. **The static world** (buildings, rooms, terrain, lighting) is baked once into a **Scene Capsule**: a set of 360-degree RGB-D probes plus an exact 3D-ESDF. One read-only copy sits in GPU memory and every environment on the GPU reads it, so static scene memory stays O(1) in the number of environments. See [Scene Capsules](scene_capsules.md).
2. **What moves** (robot links, grasped objects, other agents) is posed each step from the simulator's link states, shaded, and depth-tested against the capsule inside the same kernels.

There is no scene graph, no draw call and no graphics API: the whole frame is computed by the **SplitSpace** operator.

## The SplitSpace operator

Source: [`src/uniraster/_csrc/splitspace_kernels.cu`](../src/uniraster/_csrc/splitspace_kernels.cu) (ABI in [`src/uniraster/_csrc/splitspace_kernels.h`](../src/uniraster/_csrc/splitspace_kernels.h)). Each step runs four kernel stages, with a fused projection/binning path for triangle-soup meshes:

| Kernel | Grid × block | What it does |
| :--- | :--- | :--- |
| `k_build_cameras` | `(⌈N_cams/128⌉) × 128` | Builds the pinhole camera bases and maps multi-agent streams to their world (`world_idx = cam_idx / K`). |
| `k_project_and_shade_verts` | `(⌈V/128⌉, N_cams) × 128` | Moves the link vertices by their batched SE(3) poses `[N_worlds, L, 7]` and shades them (hemisphere, key and fill light, ACES tone mapping). |
| `k_bin_triangles` | `(⌈T/128⌉, N_cams) × 128` | Culls triangles outside the frustum or facing away and bins the rest into 16 × 16 screen tiles with `atomicAdd`. |
| `k_project_shade_and_bin_triangles` | `(⌈T/128⌉, N_cams) × 128` | Replaces the previous two kernels when `V >= 2T`. It projects and shades the three vertices of each triangle, writes projected vertices only for triangles that pass culling, and bins them without a second pass over the full projected-vertex buffer. |
| `k_raster_lightfield_tiles` | `(num_tile_groups, N_cams) × (16, 16)` | Picks the three best visible probes once per camera tile group, intersects the view rays with their depth in up to five fixed-point steps with exact stationary-point early exit, and z-buffers dynamic triangles (`SharedTri[32]` only in the dynamic specialization). Tile grouping adapts to camera count and resolution to preserve occupancy. |

`k_raster_tiles` is the G-buffer variant of the last kernel, used by `GBufferSplitSpaceSensor`. Light-field RGB sampling uses a shared CUDA RGBA8 texture with hardware bilinear filtering when the capsule layout is supported; depth remains manually filtered with the discontinuity gate, and unsupported layouts use the original global-memory RGB sampler.

The [HIP kernels](../src/uniraster/_csrc/splitspace_kernels.hip) and [HIP header](../src/uniraster/_csrc/splitspace_hip.h) implement the same sensor interface independently. HIP pads probe colors to RGBA8 on upload, filters them in software, and stages up to 128 triangles per tile batch. A single probe at the camera origin allows direct sampling.

The Metal sources in [`splitspace_kernels.metal`](../src/uniraster/_csrc/splitspace_kernels.metal) provide the same `V >= 2T` fusion through `uniraster_project_shade_and_bin_triangles`, for both light-field and G-buffer rendering. The host dispatch in [`splitspace_metal.mm`](../src/uniraster/_csrc/splitspace_metal.mm) retains the separate projection and binning pipelines for shared-vertex meshes.

## UniSim batch renderer

`uniraster.create_batch_renderer()` exposes the standalone sensor through UniSim's
backend-neutral `BatchRenderer` contract. `materialize()` binds one canonical
`RenderSceneDescription`; `bind_cameras()` converts static geoms to a Scene Capsule
and dynamic geoms to one shared mesh per body. Fixed and body-mounted cameras use
only OpenGL axes and are resolved on the cold path, where their offsets and clipping
planes are uploaded once into device-resident buffers. A camera belongs to the
environment frame its scene is expressed in: a mounted camera rides its body, and a
fixed camera keeps its offset from the `env_origins` frame origin, so the whole
environment, static geometry and cameras together, can be placed anywhere. Tensor
pose updates retain caller-owned `pos_w` and `quat_w` views, while rendering
converts coordinates into preallocated scratch on the caller's current stream. The
full tensor output and each requested row-count selection are persistent
renderer-owned buffers. No NumPy pose, host image, or host-device conversion path is
provided.

The renderer is a plugin of the perception co-design
([impact assessment](perception-codesign.md)). UniSim converts engine state into the
scene and the body poses and the plugin never reads a native model;
`unisim.perception.PerceptionStack` binds this renderer to a backend's body-pose
plane, the same view a ray caster reads, and `uniraster.UNISIM_PERCEPTION_CONTRACT_VERSION`
is the contract version this package declares to the UniSim plugin factory.

The UniSim adapter supports CUDA and ROCm, a shared vertical FOV across each bound
camera set, and no transparency or camera filters. Unsupported features fail closed
through the declared `RendererCapabilities`.

## Optional OptiX batch renderer

`uniraster.create_batch_renderer(backend="optix")` selects an independent ray-traced
implementation of the same UniSim `BatchRenderer` contract. Following
[UniSim issue #632](https://github.com/unilabsim/unisim/issues/632), it consumes only
`RenderSceneDescription`, `CameraSpec`, and `PoseTensorView`: no MuJoCo/MJWarp model,
data, XML, or backend-specific scene projection crosses the plugin boundary.

The cold path builds one compacted triangle GAS per unique mesh and one shared AABB GAS
for analytic primitives. Every frame updates environment-local geom and camera poses,
writes one instance record per non-plane geom and world, and refits the shared top-level
IAS. Infinite planes are intersected analytically. A single OptiX megakernel generates
pinhole rays, finds the closest hit, applies direct lighting, and writes persistent FP16
RGB-D Torch buffers on the caller's stream. OptiX does not support transparency, camera
filters, or CUDA graph capture; bounded geometry that leaves its environment cell is
hidden to prevent cross-world hits.

![SpatialRT and OptiX RGB-D comparison](images/optix-splitspace-rgbd.png)

The reproducible visual and throughput comparison lives in
[`scripts/benchmarks/compare_optix_splitspace.py`](../scripts/benchmarks/compare_optix_splitspace.py).
The figure below is one RTX 4090 result at 128 × 128 with one camera, not a universal
performance guarantee.

![SpatialRT and OptiX throughput comparison](images/optix-splitspace-throughput.png)

## Code layout

```text
UniRaster/
├── src/uniraster/
│   ├── _csrc/             # independent CUDA, HIP and Metal sources
│   ├── sensors/
│   │   ├── config.py      # camera configuration and shared data
│   │   ├── geometry.py    # DynamicMeshRegistry
│   │   ├── transforms.py  # quaternion operations
│   │   ├── lightfield.py  # standalone CUDA/HIP sensor
│   │   ├── gbuffer.py     # CUDA/HIP G-buffer compositor
│   │   └── metal.py       # native Metal implementations
│   ├── ops/               # native compiler/loader and ESDFCollider
│   ├── batch_render.py    # backend selection and SplitSpace BatchRenderer lifecycle
│   ├── optix_render.py    # OptiX BatchRenderer lifecycle and device resources
│   ├── optix_kernels.py   # OptiX/Warp scene updates, intersection, and RGB-D kernels
│   ├── _scene.py          # cold-path UniSim scene-to-mesh conversion
│   ├── baker/             # capsule bakers: meshes on CUDA/HIP GPUs
│   ├── world/             # SceneCapsule loader and checks, WorldMutator
│   └── cli.py             # uniraster info | compile | inspect | smoke-test
├── scripts/
│   ├── examples/          # runnable examples; unisim_mjwarp_render_smoke.py is the contract path
│   └── benchmarks/        # throughput and 3D-ESDF benchmarks
├── tests/
└── docs/
```

On [ROCm](installation.md#amd-rocm-on-linux), `hipcc` compiles the HIP source for the active GPU and caches the library by architecture, source, header, build flags, and PyTorch HIP version.

On NVIDIA, `uniraster.ops.compiler` looks for a prebuilt library in `uniraster/_bin/` first, then for a cached build in `$UNIRASTER_CACHE_DIR`, and otherwise compiles the packaged `uniraster/_csrc/splitspace_kernels.cu` with `nvcc` for the GPU in use. Editable installs and wheels use the same native source path, so packaging no longer copies sources between directories.
