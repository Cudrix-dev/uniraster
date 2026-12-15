# Impact assessment: UniSim × UniRaster × UniRay perception co-design (#632)

The decision lives in UniSim:
[ADR — UniSim × UniRaster × UniRay Perception Co-Design](https://github.com/unilabsim/unisim/blob/main/docs/en/adr-perception-codesign.md).
This page is the UniRaster half of the M0 assessment: what the decision keeps,
changes, and removes in this repository, what a caller sees, and how to
migrate. The user guide of the boundary is UniSim's
[perception co-design](https://github.com/unilabsim/unisim/blob/main/docs/en/perception-codesign.md).

## What the decision says for a plugin

UniSim owns the conversion from physics-engine state to the perception
contracts. A plugin is engine-agnostic: it consumes a detached scene on the
cold path and a caller-owned pose view on the hot path, never a native model.
Render and ray read one body-pose plane, `SimBackend.bind_body_pose()`.
`PerceptionStack` is the frozen reference consumer, the canonical scene and
its vectors are the shared test core, and `PERCEPTION_CONTRACT_VERSION`
versions the plugin contract.

## Kept

| Interface | Why |
| --- | --- |
| `SplitSpaceBatchRenderer` and the whole tensor lifecycle: `materialize` → `bind_pose_layout` / `bind_cameras` → `update_pose_tensor` → `render_tensor` → `rebuild` / `close` | The plugin contract itself. The renderer already read only a `PoseTensorView` and already declared `supports_rebuild` |
| `RendererCapabilities` | Unchanged, including `supports_tensor_pose_sync`, `supports_device_output`, and `torch_devices=("cuda",)` |
| `uniraster._scene.convert_scene` | The cold-path turn from the public `RenderSceneDescription` into SplitSpace meshes is the plugin's own representation of a detached scene; it reads no engine model |
| `SplitSpaceSensor`, `render_from_isaac_states`, `DynamicMeshRegistry`, the Metal renderer | The sensor-level API below the contract, for callers that bring link poses from an engine outside UniSim |
| `scripts/examples/mujoco_demo.py` and the showcases that use it | The Metal-on-macOS and MJX paths that the CUDA-only contract renderer does not serve |

## Changed

| Interface | Change |
| --- | --- |
| `SplitSpaceBatchRenderer._camera_poses` | A fixed camera belongs to its environment frame. It used to stay at its world offset while the scene moved with `env_origins`, so with a non-zero origin the camera left its scene. It now keeps its offset from the frame origin, as a mounted camera rides its body |
| `uniraster.UNISIM_PERCEPTION_CONTRACT_VERSION` | Declared (`1`); the UniSim plugin factory reads it before it constructs a renderer and refuses a plugin built against another version |
| `unisim.create_batch_renderer("uniraster", ...)` | UniSim declares the plugin `available`, so the factory dispatches to this package instead of failing closed |
| `scripts/examples/unisim_mjwarp_render_smoke.py`, the README quick start, `docs/adapters.md` | The documented path binds the renderer with `PerceptionStack` instead of plumbing `get_tracked_body_views()` into a `PoseTensorView` by hand |
| `tests/test_perception_conformance.py` | Runs UniSim's `assert_perception_stack_conformance` with the real CUDA renderer |

## Removed

Nothing in the package. The README quick start no longer hand-assembles the
pose view from tracked-body views; the lower-level calls it used remain
public for a caller that brings its own poses.

## What a caller sees

- **A fixed camera follows `env_origins`.** A render with
  `env_origins=[[3, -2, 0.5], ...]` places each environment, static geometry
  and fixed cameras together, at that origin. Before, only the geometry
  moved. A loop that rendered with zero origins sees no change.
- **One code path for every backend.** `PerceptionStack` negotiates the
  backend's `perception.*` capabilities, projects the scene, builds the
  renderer through its factory, binds it to the pose plane, and publishes one
  view per physics boundary. On MJWarp the view aliases the backend's tensors
  (`PoseTransfer.ALIASED`, `h2d`, `d2h`, and synchronization counters at zero);
  on MuJoCo it is one packed host-bridge read (`PoseTransfer.PACKED_PACKET`).
  `stack.poses.transfer_stats` reports what a publication did.
- **A backend that serves no render projection is refused early.** Motrix
  raises `UnsupportedCapabilityError` from `require_perception_support()` and
  from the stack, before a renderer is constructed.

## Evidence

`tests/test_perception_conformance.py` passes UniSim's frozen vectors through
the real renderer: the quaternion convention, static and dynamic rows,
selected reset rows, rebuild, close, and the render targets of the canonical
scene seen through a top camera, with zero and with non-zero `env_origins`,
over MuJoCo (`HOST_BRIDGE`) and MJWarp (`DEVICE_RESIDENT`). The pre-existing
`unisim.assert_batch_renderer_conformance` runs in the same suite and covers
the same `env_origins` pass on the renderer alone.

## Dependency and ordering

- The package's runtime imports are unchanged: it needs nothing from UniSim
  beyond what 0.2.1 already imported (`unisim.perception.batch_render`,
  `unisim.perception.descriptors`, `unisim.utils.math`, and
  `unisim.scene.entity_state`), so `pyproject.toml` keeps
  `unisim-core>=2.10.0`.
- The conformance test and the stack example need the co-design UniSim
  (`unisim.perception.PerceptionStack`, `unisim.conformance`). In this
  repository that is the `third_party/unisim` submodule; the pull request of
  this assessment pins it to the UniSim co-design branch and must be re-pinned
  to the merged `main` commit before it merges, after the UniSim pull request.
- The engine slices of the conformance test need a CUDA device and their
  optional runtimes (`mjbatch` for the MuJoCo backend, `mujoco_warp`); without
  them the module skips.

## Follow-ups outside this repository

- A Motrix render projection and per-environment scenes remain UniSim
  follow-ups of #632.
- #614 owns the UniLab read-plan and observation consumer; UniLab is not a
  fourth contract owner.
