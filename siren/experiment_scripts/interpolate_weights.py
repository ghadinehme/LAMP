"""Interpolate between two overfit SIREN weight sets and extract meshes.

Loads the trained weights of two SIREN MLPs, linearly interpolates between
them in weight space at N steps, and runs marching cubes to extract a mesh
for each interpolated model. Optionally renders each mesh and creates a GIF.

Usage:
    python siren/experiment_scripts/interpolate_weights.py \
        --weight_a siren_overfitting/weights/styled_E_S_WWC_WM_008.pth \
        --weight_b siren_overfitting/weights/styled_E_S_WWC_WM_030.pth

    python siren/experiment_scripts/interpolate_weights.py \
        --weight_a siren_overfitting/weights/styled_E_S_WWC_WM_008.pth \
        --weight_b siren_overfitting/weights/styled_E_S_WWC_WM_042.pth \
        --n_steps 20 --resolution 256 --render --gif
"""
import argparse
import os

import numpy as np
import skimage.measure
import torch
import torch.nn as nn
import trimesh
from PIL import Image
from tqdm import tqdm


# ======================================================================
# SIREN Architecture (must match train_sdf.py)
# ======================================================================

class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, omega_0=30.0, is_first=False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class SirenMLP(nn.Module):
    def __init__(self, in_features=3, hidden_features=256, hidden_layers=3,
                 out_features=1, omega_0=30.0, omega_hidden=30.0):
        super().__init__()
        layers = [SineLayer(in_features, hidden_features,
                            omega_0=omega_0, is_first=True)]
        for _ in range(hidden_layers):
            layers.append(SineLayer(hidden_features, hidden_features,
                                    omega_0=omega_hidden))
        self.net = nn.Sequential(*layers)
        self.final_layer = nn.Linear(hidden_features, out_features)

    def forward(self, coords):
        return self.final_layer(self.net(coords))


# ======================================================================
# Weight interpolation
# ======================================================================

def interpolate_state_dicts(sd_a, sd_b, alpha):
    """Linearly interpolate: (1-alpha)*A + alpha*B."""
    return {k: (1.0 - alpha) * sd_a[k] + alpha * sd_b[k] for k in sd_a}


# ======================================================================
# Mesh extraction via marching cubes
# ======================================================================

@torch.no_grad()
def extract_mesh(model, output_path, resolution=256, max_batch=64**3,
                 symmetry_y=False, symmetry_xy=False, x_buffer=0.2,
                 y_fraction=2.0/3.0):
    """Run marching cubes on the SIREN SDF field. X extended by ±x_buffer,
    Y squashed so Y_extent = y_fraction * X_extent (default 2/3 for cars)."""
    model.eval()
    device = next(model.parameters()).device

    y_scale = (1.0 + x_buffer) * y_fraction
    voxel_origin = np.array([-1.0 - x_buffer, -1.0, -1.0])
    voxel_size = 2.0 / (resolution - 1)
    voxel_size_x = (2.0 + 2.0 * x_buffer) / (resolution - 1)
    N = resolution

    overall_index = torch.arange(0, N ** 3, dtype=torch.long)
    samples = torch.zeros(N ** 3, 4)
    samples[:, 2] = overall_index % N
    samples[:, 1] = (overall_index // N) % N
    samples[:, 0] = (overall_index // N // N) % N
    samples[:, 0] = samples[:, 0] * voxel_size_x + voxel_origin[0]
    samples[:, 1] = (samples[:, 1] * voxel_size + voxel_origin[1]) * y_scale
    samples[:, 2] = samples[:, 2] * voxel_size + voxel_origin[2]

    head = 0
    while head < N ** 3:
        end = min(head + max_batch, N ** 3)
        coords = samples[head:end, :3].to(device)
        samples[head:end, 3] = model(coords).squeeze(-1).cpu()
        head = end

    sdf_values = samples[:, 3].reshape(N, N, N)

    if symmetry_y:
        sdf_values = (sdf_values + torch.flip(sdf_values, [1])) / 2.0
    if symmetry_xy:
        # Mirror across XY plane (flip Z)
        sdf_values = (sdf_values + torch.flip(sdf_values, [2])) / 2.0

    sdf_np = sdf_values.numpy()
    try:
        verts, faces, normals, _ = skimage.measure.marching_cubes(
            sdf_np, level=0,
            spacing=[voxel_size_x, voxel_size * y_scale, voxel_size])
    except ValueError:
        return None, None

    verts += voxel_origin
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    obj_path = output_path + '.obj'
    with open(obj_path, 'w') as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

    return verts, faces


# ======================================================================
# Rendering
# ======================================================================

def _look_at(eye, target, up=np.array([0, 1, 0], dtype=float)):
    """Build a 4x4 OpenGL-convention camera-to-world matrix."""
    fwd = target - eye
    fwd /= np.linalg.norm(fwd) + 1e-8
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right) + 1e-8
    true_up = np.cross(right, fwd)
    M = np.eye(4)
    M[:3, 0] = right
    M[:3, 1] = true_up
    M[:3, 2] = -fwd
    M[:3, 3] = eye
    return M


def render_mesh_to_image(verts, faces, render_resolution=1024,
                         elevation_deg=25.0, azimuth_deg=-35.0,
                         label=None):
    """Render a mesh (verts, faces) to a PIL Image using pyrender."""
    import pyrender

    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fix_winding(mesh)
    mesh.vertices -= mesh.centroid

    scene = pyrender.Scene(
        bg_color=[255, 255, 255, 0],
        ambient_light=[0.15, 0.15, 0.15],
    )
    material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.7, 0.7, 0.7, 1.0],
        metallicFactor=0.1,
        roughnessFactor=0.8,
    )
    py_mesh = pyrender.Mesh.from_trimesh(mesh, material=material, smooth=True)
    scene.add(py_mesh)

    center = mesh.centroid
    extent = mesh.extents.max()
    cam_dist = extent * 2.0

    el = np.radians(elevation_deg)
    az = np.radians(azimuth_deg)
    eye = center + cam_dist * np.array([
        np.sin(az) * np.cos(el),
        np.sin(el),
        np.cos(az) * np.cos(el),
    ])
    cam_pose = _look_at(eye, center)

    ortho_scale = extent * 0.75
    camera = pyrender.OrthographicCamera(
        xmag=ortho_scale, ymag=ortho_scale,
        znear=0.01, zfar=cam_dist * 4.0,
    )
    scene.add(camera, pose=cam_pose)

    key = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
    scene.add(key, pose=cam_pose)

    fill_eye = center + cam_dist * np.array([
        -np.sin(az) * np.cos(el),
        np.sin(el) * 0.5,
        -np.cos(az) * np.cos(el),
    ])
    fill = pyrender.DirectionalLight(color=[0.9, 0.9, 1.0], intensity=1.5)
    scene.add(fill, pose=_look_at(fill_eye, center))

    r = pyrender.OffscreenRenderer(render_resolution, render_resolution)
    color, depth = r.render(scene, flags=pyrender.constants.RenderFlags.RGBA)
    r.delete()

    alpha = (depth > 0).astype(np.float32)
    rgb = color[:, :, :3].astype(np.float32)
    white = np.full_like(rgb, 255.0)
    composited = (rgb * alpha[..., None] + white * (1.0 - alpha[..., None]))
    img = Image.fromarray(composited.astype(np.uint8))

    if label:
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32)
        except OSError:
            font = ImageFont.load_default()
        draw.text((20, 20), label, fill=(0, 0, 0), font=font)

    return img


def make_gif(frames, output_path, duration_ms=200, loop=0):
    """Save a list of PIL Images as an animated GIF."""
    if not frames:
        return
    # Bounce: forward + reverse (excluding endpoints to avoid stutter)
    bounce = frames + frames[-2:0:-1]
    bounce[0].save(
        output_path,
        save_all=True,
        append_images=bounce[1:],
        duration=duration_ms,
        loop=loop,
    )


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Interpolate SIREN weights and extract meshes")

    parser.add_argument('--weight_a', required=True,
                        help='Path to first .pth weight file')
    parser.add_argument('--weight_b', required=True,
                        help='Path to second .pth weight file')
    parser.add_argument('--output_dir', default='siren_interpolation',
                        help='Output directory for meshes')
    parser.add_argument('--n_steps', type=int, default=10,
                        help='Number of interpolation steps (default: 10)')

    # Architecture (must match training)
    parser.add_argument('--hidden_features', type=int, default=256)
    parser.add_argument('--hidden_layers', type=int, default=3)
    parser.add_argument('--omega_0', type=float, default=30.0)

    # Mesh extraction
    parser.add_argument('--resolution', type=int, default=256)
    parser.add_argument('--symmetry_y', action='store_true',
                        help='Mirror across XZ plane (flip Y axis)')
    parser.add_argument('--symmetry_xy', action='store_true',
                        help='Mirror across XY plane (flip Z axis)')
    parser.add_argument('--y_fraction', type=float, default=2.0/3.0,
                        help='Y_extent / X_extent ratio (default 2/3 cars, '
                             'use 1/3 for planes)')

    # Rendering
    parser.add_argument('--render', action='store_true',
                        help='Render each interpolated mesh to PNG')
    parser.add_argument('--gif', action='store_true',
                        help='Create animated GIF (implies --render)')
    parser.add_argument('--render_resolution', type=int, default=1024,
                        help='Render image size (default: 1024)')
    parser.add_argument('--gif_fps', type=int, default=5,
                        help='GIF frame rate (default: 5)')

    args = parser.parse_args()

    if args.gif:
        args.render = True

    name_a = os.path.splitext(os.path.basename(args.weight_a))[0]
    name_b = os.path.splitext(os.path.basename(args.weight_b))[0]

    print(f"Weight Interpolation")
    print(f"  A: {name_a}")
    print(f"  B: {name_b}")
    print(f"  Steps: {args.n_steps}")
    print(f"  Resolution: {args.resolution}")
    print()

    sd_a = torch.load(args.weight_a, map_location='cpu')
    sd_b = torch.load(args.weight_b, map_location='cpu')

    model = SirenMLP(
        in_features=3,
        hidden_features=args.hidden_features,
        hidden_layers=args.hidden_layers,
        omega_0=args.omega_0,
    ).cuda()

    mesh_dir = os.path.join(args.output_dir, f"{name_a}__to__{name_b}")
    os.makedirs(mesh_dir, exist_ok=True)

    alphas = np.linspace(0.0, 1.0, args.n_steps + 1)
    frames = []

    for i, alpha in enumerate(tqdm(alphas, desc="Interpolating")):
        sd_interp = interpolate_state_dicts(sd_a, sd_b, alpha)
        model.load_state_dict(sd_interp)

        mesh_name = f"step_{i:03d}_alpha_{alpha:.3f}"
        mesh_path = os.path.join(mesh_dir, mesh_name)

        verts, faces = extract_mesh(
            model, mesh_path, resolution=args.resolution,
            symmetry_y=args.symmetry_y, symmetry_xy=args.symmetry_xy,
            y_fraction=args.y_fraction)

        if verts is not None:
            tqdm.write(f"  [{i}/{args.n_steps}] alpha={alpha:.3f}  "
                       f"V={len(verts)}, F={len(faces)}  -> {mesh_name}.obj")

            if args.render:
                label = f"alpha={alpha:.2f}"
                img = render_mesh_to_image(
                    verts, faces,
                    render_resolution=args.render_resolution,
                    label=label)
                img_path = os.path.join(mesh_dir, f"{mesh_name}.png")
                img.save(img_path)
                frames.append(img)
        else:
            tqdm.write(f"  [{i}/{args.n_steps}] alpha={alpha:.3f}  "
                       f"FAILED (no zero crossing)")

    print(f"\nDone. {len(alphas)} meshes saved to {mesh_dir}/")

    if args.gif and frames:
        gif_path = os.path.join(args.output_dir,
                                f"{name_a}__to__{name_b}.gif")
        duration_ms = 1000 // args.gif_fps
        make_gif(frames, gif_path, duration_ms=duration_ms)
        print(f"GIF saved to {gif_path}")


if __name__ == '__main__':
    main()
