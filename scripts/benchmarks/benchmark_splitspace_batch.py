"""Time UniSim SplitSpace fixed and mounted cameras on CUDA or HIP."""

import argparse
import statistics
import time

import numpy as np
import torch
import unisim
from unisim.perception.batch_render import CameraSpec, RenderSceneDescription
from unisim.perception.descriptors import GeomType

import uniraster


def run(n: int, res: int, mounted: bool, iterations: int) -> None:
    scene = RenderSceneDescription(
        body_names=("box",),
        geom_types=(GeomType.PLANE, GeomType.BOX),
        geom_sizes=np.array([[5.0, 5.0, 0.1], [0.25, 0.25, 0.2]]),
        geom_local_pos=np.array([[0.0, 0.0, -0.5], [0.0, 0.0, 0.0]]),
        geom_local_quat=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        geom_body_ids=np.array([-1, 0], dtype=np.intp),
        geom_colors=np.array([[0.1, 0.1, 0.9, 1.0], [0.9, 0.1, 0.1, 1.0]], dtype=np.float32),
    )
    cam = CameraSpec(
        name="top",
        width=res,
        height=res,
        fov_y=75.0,
        mount_body="box" if mounted else None,
        offset_pos=[0.0, 0.0, 2.0],
        offset_quat=[1.0, 0.0, 0.0, 0.0],
        far=10.0,
    )
    renderer = uniraster.create_batch_renderer(num_envs=n, width=res, height=res, face_res=128)
    renderer.materialize(scene)
    renderer.bind_pose_layout(scene.body_names)
    renderer.bind_cameras((cam,))
    pos = torch.zeros((n, 1, 3), device="cuda")
    pos[:, 0, 0] = torch.linspace(-0.1, 0.1, n, device="cuda")
    quat = torch.zeros((n, 1, 4), device="cuda")
    quat[..., 0] = 1.0
    poses = [unisim.PoseTensorView(scene.body_names, p, quat) for p in (pos, -pos)]

    def steps(count: int):
        for i in range(count):
            renderer.update_pose_tensor(poses[i % 2])
            frame = renderer.render_tensor().rgbd
        torch.cuda.synchronize()
        return frame

    frame = steps(15)
    center = frame[:, 0, res // 2, res // 2]
    floor = frame[:, 0, res // 4, res // 4]
    assert torch.isfinite(frame).all()
    assert (center[:, 0] > center[:, 2]).all() and (floor[:, 2] > floor[:, 0]).all()
    assert (center[:, 3] - 1.8).abs().max() < 0.02
    assert (floor[:, 3] - 2.5).abs().max() < 0.05
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        steps(iterations)
        samples.append((time.perf_counter() - start) / iterations)
    dt = statistics.median(samples)
    print(
        "mounted" if mounted else "fixed",
        res,
        n,
        f"{1000 * dt:.3f} ms/batch {n / dt:.0f} images/s",
        flush=True,
    )
    renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--envs", type=int, nargs="+", default=[1, 64, 256])
    parser.add_argument("--res", type=int, nargs="+", default=[64, 128])
    args = parser.parse_args()
    for resolution in args.res:
        for batch in args.envs:
            for moving in (False, True):
                run(batch, resolution, moving, args.iters)
