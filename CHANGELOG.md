# Changelog

## Unreleased

- **OptiX batch renderer:** add an optional `backend="optix"` implementation of the UniSim `BatchRenderer` contract, with backend-neutral scene/pose inputs, shared mesh GAS, per-world instance refits, analytic primitives and planes, and persistent FP16 RGB-D Torch output. Add the pinned `optix` extra for Python 3.12+, native conformance coverage, documentation, and a reproducible SpatialRT/OptiX visual and throughput comparison.

## 0.2.1 - 2026-12-14

- **Visual domain randomization:** port SpatialRT's Visual DR architecture to both native CUDA and Metal backends. Randomize camera mounting and intrinsics, dynamic-link materials, key lighting, and procedural tabletops per episode; apply photometric and RGB-D sensor degradation with per-frame noise, dropout, and quantization.
- **Rendering compatibility:** preserve clean RGB-D alongside randomized observations, support deterministic full or partial resets, and retain bit-exact output through the original native paths when DR is disabled. Add reproducible Metal/CUDA render matrices and native regression coverage.

## 0.2.0 - 2026-12-14

- **Performance:** fuse dynamic-mesh projection, shading, culling, and tile binning on CUDA and Metal for triangle-soup meshes (`V >= 2T`). The fused path writes projected vertices only for visible triangles and avoids a full projected-vertex read pass during binning; shared-vertex meshes retain the separate-kernel path. Rendering output is unchanged.

## 0.1.1 - 2026-12-12

First release on the UniSim 2.10 batch-render contract, part of unilabsim/unisim#614.

- **Breaking:** require `unisim-core>=2.10.0`. The plugin imports the contract from `unisim.perception.batch_render` and `unisim.perception.descriptors` and uses only the tensor lifecycle (`bind_pose_layout`, `update_pose_tensor`, `render_tensor`). 0.1.0 declared `unisim-core>=2.9.4`, which has neither module.
- **Fixed:** a camera whose optical axis is exactly vertical rendered its image rotated about that axis by an angle unrelated to its roll (90 degrees for the identity frame). Overhead cameras now follow the OpenGL image orientation.
- **Added:** `scripts/examples/unisim_mjwarp_render_smoke.py` renders an MJWarp scene through UniSim's public API, checks the frames against the simulated poses, and measures throughput.

Create renderers with `uniraster.create_batch_renderer(...)`. `unisim.create_batch_renderer("uniraster", ...)` fails closed until UniSim marks the plugin `available`.
