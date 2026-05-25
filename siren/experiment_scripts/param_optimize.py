"""Parametric weight-space optimization for SIREN car models.

Given a set of SIREN weight files (one per DrivAerNet car) and their
parametric descriptions from the CSV, solves an SLSQP optimisation to find
a convex combination of the existing cars whose parameters best match a
desired target.  The blended weights are then decoded to a mesh.

Modes
-----
1. **target** (default): specify target parameter values (or let the script
   pick a random feasible target) and solve for the optimal blend.

2. **sweep**: pick one parameter and sweep it from its observed min to max
   (all other parameters held at their median), generating a mesh at each
   step.  Optionally produces a GIF.

Usage examples
--------------
    # Random target, decode mesh
    python siren/experiment_scripts/param_optimize.py

    # Specific target for two parameters (others at median)
    python siren/experiment_scripts/param_optimize.py \
        --target A_Car_Length=60 B_Ramp_Angle=5

    # Sweep A_Car_Length from min to max in 12 steps, render + GIF
    python siren/experiment_scripts/param_optimize.py \
        --sweep A_Car_Length --n_steps 12 --render --gif
"""
import argparse
import glob
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skimage.measure
import torch
import torch.nn as nn
from scipy.optimize import minimize
from tqdm import tqdm

# Reuse rendering from interpolate_weights.py
sys.path.insert(0, os.path.dirname(__file__))
from interpolate_weights import render_mesh_to_image, make_gif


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
# Helpers
# ======================================================================

GEOM_PARAMS = [
    'B_Ramp_Angle', 'B_Diffusor_Angle', 'B_Trunklid_Angle',
    'C_Side_Mirrors_Rotation', 'D_Rear_Window_Inclination',
    'D_Winscreen_Inclination', 'C_Side_Mirrors_Translate_X',
    'C_Side_Mirrors_Translate_Z', 'D_Winscreen_Length',
    'D_Rear_Window_Length', 'E_A_B_C_Pillar_Thickness',
    'G_Trunklid_Curvature', 'G_Trunklid_Length',
    'H_Front_Bumper_Curvature', 'H_Front_Bumper_Length',
    'F_Door_Handles_Thickness', 'F_Door_Handles_Z_Position',
    'E_Fenders_Arch_Offset', 'A_Car_Length',
    'F_Door_Handles_X_Position', 'A_Car_Width',
    'A_Car_Roof_Height', 'A_Car_Green_House_Angle',
]

AERO_PARAMS = ['Average Cd', 'Average Cl', 'Average Cl_f', 'Average Cl_r']

ALL_PARAMS = GEOM_PARAMS + AERO_PARAMS


def extract_experiment_name(stem: str, regex: str = r'styled_([A-Z]_\S+?_\d+)') -> str:
    """Extract the experiment ID from a weight filename stem."""
    m = re.match(regex, stem)
    return m.group(1) if m else stem


def load_cars(weight_dir, csv_path, param_cols,
              experiment_regex=r'styled_([A-Z]_\S+?_\d+)',
              csv_index_col='Experiment'):
    """Load weight files and matching parameter rows.

    Returns
    -------
    names : list[str]     – experiment IDs
    params : np.ndarray   – (N, D) parameter matrix
    state_dicts : list    – list of state dicts (CPU tensors)
    param_names : list    – column names used
    """
    pth_files = sorted(glob.glob(os.path.join(weight_dir, '*.pth')))
    if not pth_files:
        raise FileNotFoundError(f"No .pth files in {weight_dir}")

    df = pd.read_csv(csv_path, index_col=csv_index_col)
    # Keep only columns that exist in the CSV
    param_cols = [c for c in param_cols if c in df.columns]

    # Normalize index to string so int/str CSV indices both work
    df.index = df.index.astype(str)

    names, params_list, sds = [], [], []
    for pth in pth_files:
        stem = os.path.splitext(os.path.basename(pth))[0]
        exp_id = extract_experiment_name(stem, experiment_regex)
        # Strip any leading zeros for numeric comparison fallback
        candidates = [exp_id, exp_id.lstrip('0') or '0']
        match_id = next((c for c in candidates if c in df.index), None)
        if match_id is None:
            continue
        row = df.loc[match_id, param_cols].values.astype(np.float64)
        if np.any(np.isnan(row)):
            continue
        names.append(exp_id)
        params_list.append(row)
        sds.append(torch.load(pth, map_location='cpu', weights_only=True))

    params = np.stack(params_list)
    print(f"Loaded {len(names)} cars with {params.shape[1]} parameters")
    return names, params, sds, param_cols


# ======================================================================
# Optimisation
# ======================================================================

def solve_blend(params, target, verbose=True, param_weights=None):
    """Find convex combination alphas minimising ||params^T alpha - target||^2.

    Parameters
    ----------
    params  : (N, D) array – each row is one car's parameters
    target  : (D,) array  – desired parameter vector
    param_weights : (D,) array or None – per-parameter importance weights.
        0 = ignore that parameter, 1 = normal. Default: all ones.

    Returns
    -------
    alphas  : (N,) array  – convex weights (sum=1, each >= 0)
    achieved : (D,) array – params^T @ alphas
    residual : float      – L2 norm of (achieved - target)
    """
    N, D = params.shape
    # Normalise so all parameters contribute equally
    mu = params.mean(axis=0)
    sigma = params.std(axis=0)
    sigma[sigma < 1e-12] = 1.0
    P_norm = (params - mu) / sigma
    t_norm = (target - mu) / sigma

    # Per-parameter weighting
    if param_weights is None:
        w = np.ones(D)
    else:
        w = np.asarray(param_weights, dtype=np.float64)

    def objective(alpha):
        diff = P_norm.T @ alpha - t_norm
        return float(np.sum(w * diff ** 2))

    def jac(alpha):
        diff = P_norm.T @ alpha - t_norm
        return 2.0 * P_norm @ (w * diff)

    x0 = np.ones(N) / N
    constraints = {'type': 'eq', 'fun': lambda a: np.sum(a) - 1.0}
    bounds = [(0.0, 1.0)] * N

    res = minimize(objective, x0, method='SLSQP', constraints=constraints, #Sbounds=bounds,
                   options={'maxiter': 1000, 'ftol': 1e-12})

    alphas = res.x
    achieved = params.T @ alphas
    residual = float(np.linalg.norm(achieved - target))

    print(np.sum(alphas), alphas.min(), alphas.max())

    if verbose:
        print(f"\nOptimisation {'converged' if res.success else 'FAILED'} "
              f"(status {res.status})")
        print(f"  Residual (L2): {residual:.6f}")
        nonzero = alphas > 1e-4
        print(f"  Active cars: {nonzero.sum()} / {N}")

    return alphas, achieved, residual


def blend_state_dicts(state_dicts, alphas):
    """Blend multiple state dicts: sum_i alpha_i * sd_i."""
    active = [(sd, a) for sd, a in zip(state_dicts, alphas)]
    blended = {}
    keys = active[0][0].keys()
    for k in keys:
        blended[k] = sum(a * sd[k].float() for sd, a in active)
    return blended


# ======================================================================
# Mesh extraction (same as interpolate_weights.py)
# ======================================================================

@torch.no_grad()
def extract_mesh(model, output_path, resolution=256, max_batch=64**3,
                 symmetry_y=False, symmetry_xy=False, x_buffer=0.2,
                 y_fraction=2.0/3.0):
    # x_buffer extends the X (length) grid on both ends so length-extrapolated
    # sweeps don't clip the car's nose / tail at the bbox boundary.
    model.eval()
    device = next(model.parameters()).device

    # Y is squashed so Y_extent = y_fraction * X_extent (including x_buffer).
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
        # Mirror across XY plane (flip Z): SDF(x,y,z) = SDF(x,y,-z)
        sdf_values = (sdf_values + torch.flip(sdf_values, [2])) / 2.0

    sdf_np = sdf_values.numpy()
    try:
        verts, faces, normals, _ = skimage.measure.marching_cubes(
            sdf_np, level=0,
            spacing=[voxel_size_x, voxel_size * y_scale, voxel_size])
    except ValueError:
        return None, None, sdf_np

    verts += voxel_origin
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    obj_path = output_path if output_path.endswith('.obj') else output_path + '.obj'
    with open(obj_path, 'w') as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

    return verts, faces, sdf_np


# ======================================================================
# Cross-section contour plots
# ======================================================================

def save_cross_sections(sdf_np, output_path, resolution=256, n_slices=5,
                        x_buffer=0.2, y_fraction=2.0/3.0):
    """Save 2D contour plots of SDF cross-sections along X, Y, Z.

    For each axis, plots n_slices evenly-spaced slices in a single figure.
    The zero-level contour (surface) is highlighted in black.
    """
    N = sdf_np.shape[0]
    voxel_size = 2.0 / (N - 1)

    # Physical coordinate arrays for each axis
    y_scale = (1.0 + x_buffer) * y_fraction
    coords_x = np.linspace(-1.0 - x_buffer, 1.0 + x_buffer, N)
    coords_y = np.linspace(-1.0, 1.0, N) * y_scale  # Y_extent = y_fraction * X_extent
    coords_z = np.linspace(-1.0, 1.0, N)

    axis_info = [
        ('X', 0, coords_x, ('Y', coords_y), ('Z', coords_z)),
        ('Y', 1, coords_y, ('X', coords_x), ('Z', coords_z)),
        ('Z', 2, coords_z, ('X', coords_x), ('Y', coords_y)),
    ]

    sdf_clamp = 0.1

    for axis_name, axis_idx, axis_coords, (h_name, h_coords), (v_name, v_coords) in axis_info:
        indices = np.linspace(0, N - 1, n_slices + 2, dtype=int)[1:-1]

        fig, axes = plt.subplots(1, n_slices, figsize=(4 * n_slices, 4))
        if n_slices == 1:
            axes = [axes]

        for ax, si in zip(axes, indices):
            if axis_idx == 0:
                sdf_slice = sdf_np[si, :, :]
            elif axis_idx == 1:
                sdf_slice = sdf_np[:, si, :]
            else:
                sdf_slice = sdf_np[:, :, si]

            pos = axis_coords[si]
            sdf_clamped = np.clip(sdf_slice, -sdf_clamp, sdf_clamp)

            # Filled contour
            cf = ax.contourf(h_coords, v_coords, sdf_clamped.T,
                             levels=50, cmap='RdBu_r',
                             vmin=-sdf_clamp, vmax=sdf_clamp)
            # Zero-level contour (surface boundary)
            ax.contour(h_coords, v_coords, sdf_slice.T,
                       levels=[0], colors='k', linewidths=1.5)
            ax.set_xlabel(h_name)
            ax.set_ylabel(v_name)
            ax.set_title(f"{axis_name}={pos:.2f}")
            ax.set_aspect('equal')

        fig.suptitle(f"SDF cross-sections along {axis_name}", fontsize=14)
        fig.tight_layout()
        cross_dir = os.path.join(os.path.dirname(output_path) or '.',
                                 f"cross_{axis_name}")
        os.makedirs(cross_dir, exist_ok=True)
        fname = os.path.basename(output_path) + f"_cross_{axis_name}.png"
        fig.savefig(os.path.join(cross_dir, fname), dpi=150)
        plt.close(fig)


# ======================================================================
# Main modes
# ======================================================================

def run_target(args, names, params, state_dicts, param_names, model):
    """Solve for a single target and generate the mesh."""
    p_min = params.min(axis=0)
    p_max = params.max(axis=0)
    p_med = np.median(params, axis=0)

    # Build target vector
    if args.target:
        # Start from median, override specified parameters
        target = p_med.copy()
        for spec in args.target:
            if '=' not in spec:
                raise ValueError(f"Invalid target spec '{spec}', use name=value")
            pname, val = spec.split('=', 1)
            if pname not in param_names:
                raise ValueError(
                    f"Unknown parameter '{pname}'. Available:\n  "
                    + '\n  '.join(param_names))
            idx = param_names.index(pname)
            target[idx] = float(val)
    elif args.random_target:
        # Random within observed range
        rng = np.random.default_rng(args.seed)
        target = rng.uniform(p_min, p_max)
    else:
        # Default: random
        rng = np.random.default_rng(args.seed)
        target = rng.uniform(p_min, p_max)

    print("\n--- Target parameters ---")
    for i, pn in enumerate(param_names):
        marker = ''
        if target[i] < p_min[i] or target[i] > p_max[i]:
            marker = '  [OUT OF RANGE]'
        print(f"  {pn:>40s} = {target[i]:>12.4f}  "
              f"(range [{p_min[i]:.4f}, {p_max[i]:.4f}]){marker}")

    alphas, achieved, residual = solve_blend(params, target)

    print("\n--- Achieved parameters ---")
    for i, pn in enumerate(param_names):
        err = abs(achieved[i] - target[i])
        print(f"  {pn:>40s} = {achieved[i]:>12.4f}  "
              f"(target {target[i]:.4f}, err {err:.4f})")

    # print("\n--- Active cars ---")
    # for i in np.argsort(-alphas):
    #     if alphas[i] < 1e-4:
    #         break
    #     print(f"  {names[i]:>25s}  alpha = {alphas[i]:.6f}")

    # Blend weights and generate mesh
    sd_blend = blend_state_dicts(state_dicts, alphas)
    model.load_state_dict(sd_blend)

    out_dir = os.path.join(args.output_dir, 'target')
    os.makedirs(out_dir, exist_ok=True)
    mesh_path = os.path.join(out_dir, 'optimised_blend')

    print(f"\nExtracting mesh (resolution={args.resolution})...")
    verts, faces, sdf_grid = extract_mesh(model, mesh_path,
                                          resolution=args.resolution,
                                          symmetry_y=args.symmetry_y,
                                          symmetry_xy=args.symmetry_xy,
                                          y_fraction=args.y_fraction)

    if verts is not None:
        print(f"  Mesh: V={len(verts)}, F={len(faces)} -> {mesh_path}.obj")
        if args.render:
            img = render_mesh_to_image(verts, faces,
                                       render_resolution=args.render_resolution,
                                       label=f"residual={residual:.4f}")
            img.save(os.path.join(out_dir, 'optimised_blend.png'))
            print(f"  Render saved")
        save_cross_sections(sdf_grid, mesh_path, resolution=args.resolution,
                            y_fraction=args.y_fraction)
        print(f"  Cross-sections saved")
    else:
        print("  FAILED – no zero crossing in marching cubes")


def run_sweep(args, names, params, state_dicts, param_names, model):
    """Sweep one parameter from min to max, solving at each step."""
    sweep_param = args.sweep
    if sweep_param not in param_names:
        raise ValueError(
            f"Unknown sweep parameter '{sweep_param}'. Available:\n  "
            + '\n  '.join(param_names))

    pidx = param_names.index(sweep_param)
    p_min = params.min(axis=0)
    p_max = params.max(axis=0)
    p_med = np.median(params, axis=0)

    # Base target = median for all parameters
    base_target = p_med.copy()

    # Apply any --target overrides (for non-sweep parameters)
    if args.target:
        for spec in args.target:
            pname, val = spec.split('=', 1)
            if pname in param_names:
                base_target[param_names.index(pname)] = float(val)

    sweep_min = p_min[pidx]
    sweep_max = p_max[pidx]
    sweep_range = sweep_max - sweep_min

    # Extrapolate beyond observed range by ±p * range
    if args.extrapolate > 0:
        sweep_min -= args.extrapolate * sweep_range
        sweep_max += args.extrapolate * sweep_range

    sweep_vals = np.linspace(sweep_min, sweep_max, args.n_steps)

    out_dir = os.path.join(args.output_dir, f'sweep_{sweep_param}')
    os.makedirs(out_dir, exist_ok=True)

    print(f"\nSweeping {sweep_param}: {sweep_min:.4f} -> {sweep_max:.4f} "
          f"({args.n_steps} steps)")

    frames = []
    for step_i, val in enumerate(tqdm(sweep_vals, desc=f"Sweep {sweep_param}")):
        target = base_target.copy()
        target[pidx] = val

        # Only constrain the swept parameter; all others are free
        sweep_weights = np.zeros(len(param_names))
        sweep_weights[pidx] = 1.0
        alphas, achieved, residual = solve_blend(
            params, target, verbose=False, param_weights=sweep_weights)
        sd_blend = blend_state_dicts(state_dicts, alphas)
        model.load_state_dict(sd_blend)

        mesh_name = f"step_{step_i:03d}_{sweep_param}_{val:.4f}"
        mesh_path = os.path.join(out_dir, mesh_name)

        verts, faces, sdf_grid = extract_mesh(model, mesh_path,
                                               resolution=args.resolution,
                                               symmetry_y=args.symmetry_y,
                                               symmetry_xy=args.symmetry_xy,
                                               y_fraction=args.y_fraction)
        if verts is not None:
            tqdm.write(f"  [{step_i:>3d}] {sweep_param}={val:>10.4f}  "
                       f"V={len(verts)}, F={len(faces)}  "
                       f"residual={residual:.4f}")
            if args.render:
                label = f"{sweep_param}={val:.2f}"
                img = render_mesh_to_image(verts, faces,
                                           render_resolution=args.render_resolution,
                                           label=label)
                img.save(os.path.join(out_dir, f"{mesh_name}.png"))
                frames.append(img)
            save_cross_sections(sdf_grid, mesh_path,
                                resolution=args.resolution,
                                y_fraction=args.y_fraction)
        else:
            tqdm.write(f"  [{step_i:>3d}] {sweep_param}={val:>10.4f}  "
                       f"FAILED (no zero crossing)")

    print(f"\nDone. {args.n_steps} meshes saved to {out_dir}/")

    if args.gif and frames:
        gif_path = os.path.join(args.output_dir,
                                f"sweep_{sweep_param}.gif")
        make_gif(frames, gif_path, duration_ms=1000 // args.gif_fps)
        print(f"GIF saved to {gif_path}")


# ======================================================================
# CLI
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Parametric optimisation in SIREN weight space",
        formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('--weight_dir', default='siren_overfitting/weights',
                        help='Directory containing .pth weight files')
    parser.add_argument('--csv', default='DrivAerNet_ParametricData.csv',
                        help='CSV with per-car parameters')
    parser.add_argument('--output_dir', default='siren_param_opt',
                        help='Output directory')
    parser.add_argument('--params', default='geom',
                        choices=['geom', 'aero', 'all'],
                        help='Which parameters to optimise over')
    parser.add_argument('--param_columns', nargs='+', default=None,
                        help='Explicit list of CSV column names to use as parameters '
                             '(overrides --params)')
    parser.add_argument('--experiment_regex', type=str,
                        default=r'styled_([A-Z]_\S+?_\d+)',
                        help='Regex to extract experiment ID from .pth filename stem')
    parser.add_argument('--csv_index_col', type=str, default='Experiment',
                        help='CSV column name to use as the experiment index')

    # Target mode
    parser.add_argument('--target', nargs='+', metavar='NAME=VALUE',
                        help='Target parameter values (e.g. A_Car_Length=60)')
    parser.add_argument('--random_target', action='store_true',
                        help='Use a random feasible target')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for target generation')

    # Sweep mode
    parser.add_argument('--sweep', type=str, default=None,
                        help='Parameter name to sweep (min to max)')
    parser.add_argument('--n_steps', type=int, default=10,
                        help='Number of sweep steps')
    parser.add_argument('--extrapolate', type=float, default=0.0,
                        help='Extrapolate sweep ±p times the observed range '
                             '(e.g. 0.2 extends 20%% beyond min/max)')

    # Architecture
    parser.add_argument('--hidden_features', type=int, default=256)
    parser.add_argument('--hidden_layers', type=int, default=3)
    parser.add_argument('--omega_0', type=float, default=30.0)

    # Mesh
    parser.add_argument('--resolution', type=int, default=256)
    parser.add_argument('--symmetry_y', action='store_true',
                        help='Mirror SDF across XZ plane (flip Y axis)')
    parser.add_argument('--symmetry_xy', action='store_true',
                        help='Mirror SDF across XY plane (flip Z axis) — '
                             'use for bilaterally-symmetric meshes like planes')
    parser.add_argument('--y_fraction', type=float, default=2.0/3.0,
                        help='Y_extent / X_extent ratio for the decode grid '
                             '(default 2/3 for cars; use 1/3 for planes)')

    # Rendering
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--gif', action='store_true',
                        help='Create GIF (sweep mode, implies --render)')
    parser.add_argument('--render_resolution', type=int, default=1024)
    parser.add_argument('--gif_fps', type=int, default=5)

    args = parser.parse_args()

    if args.gif:
        args.render = True

    # Select parameter columns
    if args.param_columns:
        param_cols = args.param_columns
    elif args.params == 'geom':
        param_cols = GEOM_PARAMS
    elif args.params == 'aero':
        param_cols = AERO_PARAMS
    else:
        param_cols = ALL_PARAMS

    names, params, state_dicts, param_names = load_cars(
        args.weight_dir, args.csv, param_cols,
        experiment_regex=args.experiment_regex,
        csv_index_col=args.csv_index_col)

    model = SirenMLP(
        in_features=3,
        hidden_features=args.hidden_features,
        hidden_layers=args.hidden_layers,
        omega_0=args.omega_0,
    ).cuda()

    if args.sweep:
        run_sweep(args, names, params, state_dicts, param_names, model)
    else:
        run_target(args, names, params, state_dicts, param_names, model)


if __name__ == '__main__':
    main()
