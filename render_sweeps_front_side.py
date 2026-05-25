#!/usr/bin/env python3
"""Re-render every sweep mesh with front and side cameras + build per-view GIFs."""
import glob
import os
import sys

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'siren', 'experiment_scripts'))
from interpolate_weights import _look_at, make_gif

# az=-90, el=0 → eye = center + cam_dist * [-1, 0, 0]  → looks along +X
# az=0,   el=0 → eye = center + cam_dist * [0,  0, 1]  → looks along -Z
VIEWS = [
    ('front', -90.0, 0.0),
    ('side',    0.0, 0.0),
]

RES = 1024


def render(mesh, az_deg, el_deg, renderer):
    import pyrender
    mesh.vertices -= mesh.centroid
    scene = pyrender.Scene(
        bg_color=[255, 255, 255, 0],
        ambient_light=[0.15, 0.15, 0.15],
    )
    material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.7, 0.7, 0.7, 1.0],
        metallicFactor=0.1, roughnessFactor=0.8,
    )
    py_mesh = pyrender.Mesh.from_trimesh(mesh, material=material, smooth=True)
    scene.add(py_mesh)

    center = mesh.centroid
    extent = mesh.extents.max()
    cam_dist = extent * 2.0
    el = np.radians(el_deg)
    az = np.radians(az_deg)
    eye = center + cam_dist * np.array([
        np.sin(az) * np.cos(el),
        np.sin(el),
        np.cos(az) * np.cos(el),
    ])
    cam_pose = _look_at(eye, center)
    ortho = extent * 0.75
    camera = pyrender.OrthographicCamera(
        xmag=ortho, ymag=ortho, znear=0.01, zfar=cam_dist * 4.0)
    scene.add(camera, pose=cam_pose)

    key = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
    scene.add(key, pose=cam_pose)
    fill_eye = center + cam_dist * np.array([
        -np.sin(az) * np.cos(el), np.sin(el) * 0.5,
        -np.cos(az) * np.cos(el),
    ])
    fill = pyrender.DirectionalLight(color=[0.9, 0.9, 1.0], intensity=1.5)
    scene.add(fill, pose=_look_at(fill_eye, center))

    color, depth = renderer.render(scene, flags=pyrender.constants.RenderFlags.RGBA)
    alpha = (depth > 0).astype(np.float32)
    rgb = color[:, :, :3].astype(np.float32)
    white = np.full_like(rgb, 255.0)
    composited = rgb * alpha[..., None] + white * (1.0 - alpha[..., None])
    return Image.fromarray(composited.astype(np.uint8))


def process_sweep_dir(sweep_dir, renderer):
    """sweep_dir: e.g. .../sweeps/sweep_A_Car_Length/"""
    obj_files = sorted(glob.glob(os.path.join(sweep_dir, '*.obj')))
    if not obj_files:
        return

    parent = os.path.dirname(sweep_dir)
    sweep_name = os.path.basename(sweep_dir)  # sweep_A_Car_Length

    for view_name, az, el in VIEWS:
        frames = []
        for obj in obj_files:
            stem = os.path.splitext(os.path.basename(obj))[0]
            out_png = os.path.join(sweep_dir, f'{stem}_{view_name}.png')
            mesh = trimesh.load(obj, force='mesh')
            img = render(mesh, az, el, renderer)
            img.save(out_png)
            frames.append(img)
        gif_path = os.path.join(parent, f'{sweep_name}_{view_name}.gif')
        make_gif(frames, gif_path, duration_ms=200)
        print(f'  [{view_name}] {len(frames)} frames -> {gif_path}')


def main():
    import argparse
    import pyrender
    parser = argparse.ArgumentParser()
    parser.add_argument('--cars', nargs='+',
                        default=['C-HR', 'Porsche', 'Supra', 'Plane'],
                        help='Car subdirs under pipeline_out to render')
    args = parser.parse_args()

    renderer = pyrender.OffscreenRenderer(RES, RES)

    base = os.path.dirname(__file__)
    for car in args.cars:
        car_root = os.path.join(base, 'pipeline_out', car)
        sweep_roots = sorted([d for d in os.listdir(car_root)
                              if d == 'sweeps' or d.startswith('sweeps_')]) \
                      if os.path.isdir(car_root) else []
        for sweeps_root in sweep_roots:
            root = os.path.join(car_root, sweeps_root)
            if not os.path.isdir(root):
                continue
            sweep_dirs = sorted(d for d in glob.glob(os.path.join(root, 'sweep_*'))
                                if os.path.isdir(d))
            print(f'\n=== {car}/{sweeps_root}: {len(sweep_dirs)} sweep dirs ===')
            for sd in sweep_dirs:
                print(f' {os.path.basename(sd)}')
                process_sweep_dir(sd, renderer)
    renderer.delete()
    print('\nAll renders complete')


if __name__ == '__main__':
    main()
