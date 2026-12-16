"""Run under rocprofv3 --kernel-trace or compare HIP shared libraries in ABBA order.

The setup dispatch renders a static cache. Each subsequent case has six warmups,
then --iters measured frames. Supply --libs A.so B.so [C.so ...] without a
profiler to compare each candidate to A. Errors are max RGB, max depth in m,
and the fraction of differing FP16 components.
"""

import argparse
import ctypes
import json
import statistics
import time
from pathlib import Path

import torch

import uniraster as ur


def setup(args):
    n, size = args.envs, args.size
    if not args.arena.exists():
        ur.build_demo_arena_capsule(args.arena, device="cuda", face_res=192)
    reg = ur.DynamicMeshRegistry()
    reg.add_box_link((0.36, 0.36, 0.36), name="cube")
    reg.add_cylinder_link(0.18, 0.48, name="cylinder")
    if args.dense:
        for i in range(64):
            reg.add_cylinder_link(0.085, 0.32, segs=32, name=f"post_{i}")
    cfg = ur.SplitSpaceCameraCfg(capsule_path=args.arena, width=size, height=size)
    sensor = ur.SplitSpaceSensor(cfg, n, device="cuda:0", dynamic_meshes=reg)
    assert sensor.P == 16
    links = sensor.num_links
    print(f"geometry: {links} links, {sensor.T} triangles", flush=True)
    with torch.device("cuda"):
        pos = torch.zeros(n, links, 3)
        pos[:, 0, 0] = torch.linspace(-0.12, 0.12, n)
        pos[:, 1, 0] = 0.45
        if args.dense:
            i = torch.arange(64)
            pos[:, 2:, 0] = (i % 8 - 3.5) * 0.27
            pos[:, 2:, 1] = (i // 8 - 3.5) * 0.27
            pos[:, 2:, 2] = 0.12
        quat = torch.zeros(n, links, 4)
        quat[..., 0] = 1
        mount = torch.tensor([0], dtype=torch.int32)
        fixed = torch.tensor([-1], dtype=torch.int32)
        offset = torch.tensor([[0.0, 0.0, 1.6]])
        rot = torch.tensor([[0.731, 0.682, 0.02, 0.0]] if args.tilt else [[1.0, 0.0, 0.0, 0.0]])
        far = torch.tensor([25.0])
        packed = torch.empty(n, links, 7)
    # Put a nearby probe first, leaving the whole multi-probe set intact.
    for buf in (sensor.probes_pos, sensor.probes_rgb, sensor.probes_rad):
        buf[[0, 5]] = buf[[5, 0]]

    def render():
        return sensor.render_fused_batch(
            pos,
            quat,
            None,
            ids,
            offset,
            rot,
            far,
            packed,
            n,
            1,
            fixed_bg_rgbd_f16=bg,
            all_cameras_fixed=bg is not None,
        )

    ids, bg = fixed, None
    sensor._has_user_dyn = False
    cache = render()[:1].clone()
    original = sensor._fn_fused
    for case in args.cases:
        sensor._fn_fused = original
        sensor._has_user_dyn = case != "static"
        sensor.P = 1 if case in ("one", "zero") else 16
        ids = fixed if case in ("fixed", "zero") else mount
        bg = cache if case == "fixed" else None
        offset[:] = torch.tensor([[0.0, 0.0, 1.6]], device="cuda")
        if case == "zero":
            offset[:] = sensor.probes_pos[0] / torch.tensor([100.0, -100.0, 100.0], device="cuda")
        yield case, sensor, render


def measure(render, count):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(count):
        render()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start) / count


def compare(sensor, render, paths, args):
    libs = [ctypes.CDLL(str(p.resolve())) for p in paths]
    funcs = [lib.uniraster_cuda_render_batch_fused for lib in libs]
    original = sensor.probes_rgb
    rgb = original[..., :3].contiguous()
    rgba = original if original.shape[-1] == 4 else torch.nn.functional.pad(rgb, (0, 1), value=255)
    buffers = [rgba if hasattr(lib, "uniraster_hip_probe_channels") else rgb for lib in libs]

    def bind(idx):
        sensor.probes_rgb = buffers[idx]
        sensor._fn_fused = funcs[idx]

    for idx, fn in enumerate(funcs):
        fn.argtypes, fn.restype = sensor._fn_fused.argtypes, sensor._fn_fused.restype
        bind(idx)
        measure(render, 4)
    bind(0)
    ref = render().clone()
    bind(1)
    result = render()
    diff = (ref - result).abs()
    error = [diff[..., :3].max().item(), diff[..., 3].max().item(), (ref != result).float().mean().item()]
    del ref, diff
    rounds = []
    for _ in range(args.rounds):
        times = []
        for idx in (0, 1, 1, 0):
            bind(idx)
            measure(render, 2)
            times.append(round(measure(render, args.iters), 5))
        rounds.append(times)
    sensor.probes_rgb = original
    ratios = [(a + d) / (b + c) for a, b, c, d in rounds]
    return dict(error=error, ms=rounds, speedup=round(statistics.median(ratios), 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", type=Path, default=Path("perf_arena.npz"))
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=["fixed", "one", "multi", "static", "zero"],
        default=["fixed", "one", "multi", "static", "zero"],
    )
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--tilt", action="store_true")
    parser.add_argument("--libs", nargs="+", type=Path)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if not torch.version.hip:
        parser.error("Use a ROCm PyTorch build")
    if args.libs and len(args.libs) < 2:
        parser.error("Pass a baseline and at least one candidate")
    if min(args.iters, args.rounds, args.envs, args.size) < 1:
        parser.error("Counts must be positive")
    for case, sensor, render in setup(args):
        measure(render, 6)
        if not args.libs:
            print(case, measure(render, args.iters), flush=True)
        else:
            for candidate in args.libs[1:]:
                print(
                    case,
                    candidate.name,
                    json.dumps(compare(sensor, render, [args.libs[0], candidate], args)),
                    flush=True,
                )
