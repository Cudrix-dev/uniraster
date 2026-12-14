# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Integration tests for the native Metal backend and the examples-only MuJoCo bridge."""

from __future__ import annotations

import math
import platform
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

import uniraster
from uniraster.sensors import DynamicMeshRegistry, SplitSpaceCameraCfg

ROOT = Path(__file__).resolve().parents[1]
# The MuJoCo bridge is a repository script, not an installed package.
sys.path.insert(0, str(ROOT))


def make_capsule(path: Path, depth_cm: float = 500.0) -> Path:
    uniraster.SceneCapsule(
        probes_pos_m=np.zeros((1, 3), dtype=np.float32),
        probes_rgb_u8=np.tile(np.array([64, 128, 192], dtype=np.uint8), (1, 6, 4, 4, 1)),
        probes_rad_cm=np.full((1, 6, 4, 4), depth_cm, dtype=np.float32),
    ).save(path)
    return path


@unittest.skipUnless(platform.system() == "Darwin", "Metal integration requires macOS")
class TestMetalSplitSpace(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        capsule_dir = ROOT / "build" / "test_capsules"
        capsule_dir.mkdir(parents=True, exist_ok=True)
        cls.capsule_path = make_capsule(capsule_dir / "constant_room.npz")

    def test_factory_lightfield_and_dynamic_occlusion(self) -> None:
        reg = DynamicMeshRegistry()
        reg.add_box_link((0.2, 0.2, 0.2), color_rgb=(0.9, 0.1, 0.1), name="cube")
        cfg = SplitSpaceCameraCfg(
            capsule_path=self.capsule_path,
            width=32,
            height=32,
            offset_pos=(0.0, 0.0, 0.0),
        )
        sensor = uniraster.SplitSpaceSensor(cfg, num_envs=1, device="metal", dynamic_meshes=reg)
        self.assertIsInstance(sensor, uniraster.MetalSplitSpaceSensor)
        self.assertEqual(sensor.device, "metal")
        base_pos = torch.zeros((1, 3), dtype=torch.float32)
        # OpenGL cameras look along local -Z; rotate -90 degrees about Y to look along world +X.
        base_quat = torch.tensor([[math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0]])
        links = torch.tensor([[[2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]])
        frame = sensor.render_from_isaac_states(base_pos, base_quat, dynamic_link_states_w=links)
        self.assertEqual(frame.device.type, "cpu")
        self.assertEqual(frame.dtype, torch.float16)
        self.assertEqual(tuple(frame.shape), (1, 32, 32, 4))
        self.assertAlmostEqual(float(frame[0, 16, 16, 3]), 1.9, delta=0.02)
        focal = 16.0 / math.tan(math.radians(cfg.fov_deg * 0.5))
        ray_xy = (0.5 - 16.0) / focal
        corner_depth = 5.0 / math.sqrt(1.0 + 2.0 * ray_xy * ray_xy)
        self.assertAlmostEqual(float(frame[0, 0, 0, 3]), corner_depth, delta=0.02)
        self.assertGreater(float(frame[0, 16, 16, 0]), float(frame[0, 16, 16, 2]))

        links[:, 0, 0] = 4.0
        moved = sensor.render_from_isaac_states(base_pos, base_quat, dynamic_link_states_w=links)
        self.assertAlmostEqual(float(moved[0, 16, 16, 3]), 3.9, delta=0.02)
        sensor.close()

    def test_static_lightfield_reuses_buffers_and_updates_cameras(self) -> None:
        sensor = uniraster.SplitSpaceSensor(
            SplitSpaceCameraCfg(self.capsule_path, width=32, height=32),
            num_envs=2,
            device="metal",
            dynamic_meshes=None,
        )
        cams = np.zeros((2, 6), dtype=np.float32)
        frame = sensor.render_raw_metal(cams)
        self.assertEqual(frame.dtype, torch.float16)
        self.assertEqual(tuple(frame.shape), (2, 32, 32, 4))
        for depth in frame[:, 16, 16, 3]:
            self.assertAlmostEqual(float(depth), 5.0, delta=0.02)

        cams[:, 0] = 200.0
        moved = sensor.render_raw_metal(cams)
        for depth in moved[:, 16, 16, 3]:
            self.assertAlmostEqual(float(depth), 3.0, delta=0.02)
        rgb = sensor.render_raw_metal(cams, rgbd=False)
        self.assertEqual(rgb.dtype, torch.uint8)
        self.assertEqual(tuple(rgb.shape), (2, 32, 32, 3))
        sensor.close()

    def test_gbuffer_compositor(self) -> None:
        reg = DynamicMeshRegistry()
        reg.add_box_link((0.2, 0.2, 0.2), color_rgb=(0.9, 0.1, 0.1), name="cube")
        bg_rgb = np.zeros((2, 32, 32, 3), dtype=np.uint8)
        bg_rgb[..., :] = (64, 128, 192)
        bg_depth = np.full((2, 32, 32), 500.0, dtype=np.float32)
        sensor = uniraster.GBufferSplitSpaceSensor(reg, bg_rgb, bg_depth, max_envs=2, device="metal")
        self.assertIsInstance(sensor, uniraster.MetalGBufferSplitSpaceSensor)
        cams = np.zeros((2, 6), dtype=np.float32)
        poses = np.array(
            [
                [[200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
                [[400.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            ],
            dtype=np.float32,
        )
        frame = sensor.render(poses, cams, bg_indices_gpu=np.array([1, 0], dtype=np.int32))
        self.assertAlmostEqual(float(frame[0, 16, 16, 3]), 1.9, delta=0.02)
        self.assertAlmostEqual(float(frame[1, 16, 16, 3]), 3.9, delta=0.02)
        self.assertAlmostEqual(float(frame[0, 0, 0, 3]), 5.0, delta=0.02)
        rgb = sensor.render(poses, cams, rgbd=False)
        self.assertEqual(rgb.dtype, torch.uint8)
        self.assertEqual(tuple(rgb.shape), (2, 32, 32, 3))
        sensor.close()

    def test_triangle_soup_render_matches_shared_vertex_mesh(self) -> None:
        points = np.array([(0.0, x, y) for y in (-1.0, 0.0, 1.0) for x in (-1.0, 0.0, 1.0)], dtype=np.float32)
        triangles = np.array(
            [
                [0, 3, 4],
                [0, 4, 1],
                [1, 4, 5],
                [1, 5, 2],
                [3, 6, 7],
                [3, 7, 4],
                [4, 7, 8],
                [4, 8, 5],
            ],
            dtype=np.int32,
        )
        flat_indices = triangles.reshape(-1)
        mesh_forms = (
            (points, flat_indices, (9, 8)),
            (points[flat_indices], np.arange(flat_indices.size, dtype=np.int32), (24, 8)),
        )
        gbuffer_frames = []
        lightfield_frames = []
        for vertices, indices, mesh_shape in mesh_forms:
            reg = DynamicMeshRegistry()
            reg.add_link_mesh(
                vertices,
                indices,
                vertex_normals_m=np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(vertices), 1)),
                vertex_roughness=np.full(len(vertices), -1.0, dtype=np.float32),
            )
            bg_rgb = np.full((1, 32, 32, 3), 64, dtype=np.uint8)
            bg_depth = np.full((1, 32, 32), 500.0, dtype=np.float32)
            sensor = uniraster.GBufferSplitSpaceSensor(reg, bg_rgb, bg_depth, max_envs=1, device="metal")
            self.assertEqual((sensor.V, sensor.T), mesh_shape)
            cams = np.zeros((1, 6), dtype=np.float32)
            poses = np.array([[[200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)
            gbuffer_frames.append(sensor.render(poses, cams).clone())
            poses[0, 0, 1] = 150.0
            gbuffer_frames.append(sensor.render(poses, cams).clone())
            sensor.close()

            lightfield = uniraster.SplitSpaceSensor(
                SplitSpaceCameraCfg(self.capsule_path, width=32, height=32, offset_pos=(0, 0, 0)),
                num_envs=1,
                device="metal",
                dynamic_meshes=reg,
            )
            poses[0, 0, 1] = 0.0
            lightfield_frames.append(lightfield.render_raw_metal(cams, poses).clone())
            poses[0, 0, 1] = 150.0
            lightfield_frames.append(lightfield.render_raw_metal(cams, poses).clone())
            lightfield.close()

        self.assertAlmostEqual(float(gbuffer_frames[0][0, 16, 16, 3]), 2.0, delta=0.02)
        self.assertAlmostEqual(float(lightfield_frames[0][0, 16, 16, 3]), 2.0, delta=0.02)
        for frames in (gbuffer_frames, lightfield_frames):
            torch.testing.assert_close(frames[2], frames[0], atol=0.0, rtol=0.0)
            torch.testing.assert_close(frames[3], frames[1], atol=0.0, rtol=0.0)

    def test_mujoco_cpu_batch_and_physics_step(self) -> None:
        import mujoco

        from scripts.examples.mujoco_demo import attach_uniraster_to_mujoco

        model = mujoco.MjModel.from_xml_string(
            """
            <mujoco>
              <worldbody>
                <body name="cube" pos="2 0 0">
                  <freejoint/>
                  <geom type="box" size="0.1 0.1 0.1" rgba="0.9 0.1 0.1 1"/>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        d0 = mujoco.MjData(model)
        d1 = mujoco.MjData(model)
        d1.qpos[:3] = (4.0, 0.0, 0.0)
        mujoco.mj_forward(model, d0)
        mujoco.mj_forward(model, d1)
        bridge = attach_uniraster_to_mujoco(
            model,
            self.capsule_path,
            num_envs=2,
            width=32,
            height=32,
            offset_pos=(0.0, 0.0, 0.0),
            offset_quat_wxyz=(math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0),
            device="auto",
        )
        self.assertEqual(bridge.backend, "metal")
        frames = bridge.render_mjdata_batch([d0, d1])
        self.assertEqual(tuple(frames.shape), (2, 32, 32, 4))
        self.assertEqual(frames.device.type, "cpu")
        self.assertAlmostEqual(float(frames[0, 16, 16, 3]), 1.9, delta=0.02)
        self.assertAlmostEqual(float(frames[1, 16, 16, 3]), 3.9, delta=0.02)

        mujoco.mj_step(model, d0)
        stepped = bridge.render(d0)
        self.assertEqual(tuple(stepped.shape), (1, 32, 32, 4))
        self.assertTrue(torch.isfinite(stepped.float()).all())
        bridge.close()


if __name__ == "__main__":
    unittest.main()
