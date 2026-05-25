#!/usr/bin/env python3
"""End-to-end LAMP pipeline: SDF sampling → anchor + finetune → sweeps.

Three stages chained:
  1. sample_sdf.py        — 1M+1M surface/SDF samples per mesh
  2. train_sdf.py (x2)    — anchor at high epochs from scratch,
                            then finetune the rest at low epochs / lr
  3. param_optimize.py    — SLSQP affine combination per swept parameter

By default LAMP sweeps every numeric column of the parametric CSV. Override
with --param_columns.

Examples
--------
  # Cars (DrivAerNet / styled), CSV indexed by "Experiment"
  python run_pipeline.py \
    --mesh_dir input_meshes/Drivaernet \
    --csv DrivAerNet_ParametricData.csv \
    --work_dir pipeline_out/Drivaernet

  # Planes — Y_extent = 1/3 of X, bilateral XY symmetry
  python run_pipeline.py \
    --mesh_dir input_meshes/Plane \
    --csv Plane_ParametricData.csv \
    --csv_index_col Experiments \
    --experiment_regex 'plane_(\\d+)' \
    --y_fraction 0.3333333 --symmetry_xy \
    --param_columns B1 B2 B3 C1 C2 C3 C4 S1 S2 S3 \
    --work_dir pipeline_out/Plane
"""
import argparse
import glob
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

PYTHON = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, description):
    print(f"\n{'=' * 70}\n  {description}\n  $ {' '.join(cmd)}\n{'=' * 70}\n")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(r.returncode)


def pick_anchor(mesh_dir, csv, csv_index_col, regex, param_columns):
    """Pick the mesh whose parameters are closest to the per-dataset mean."""
    objs = sorted(glob.glob(os.path.join(mesh_dir, '*.obj')))
    if not objs:
        sys.exit(f"ERROR: no .obj files in {mesh_dir}")
    df = pd.read_csv(csv, index_col=csv_index_col)
    df.index = df.index.astype(str)
    ids, picked = [], []
    for o in objs:
        stem = os.path.splitext(os.path.basename(o))[0]
        m = re.match(regex, stem)
        eid = m.group(1) if m else stem
        cand = [eid, eid.lstrip('0') or '0']
        match = next((c for c in cand if c in df.index), None)
        if match:
            ids.append(stem)
            picked.append(match)
    if not ids:
        sys.exit(f"ERROR: no mesh matched CSV index '{csv_index_col}' via regex '{regex}'")
    cols = param_columns or [c for c in df.columns
                             if pd.api.types.is_numeric_dtype(df[c])
                             and df[c].notna().any()]
    P = df.loc[picked, cols].values.astype(np.float64)
    mu = P.mean(0); sigma = P.std(0); sigma[sigma < 1e-12] = 1.0
    Pn = (P - mu) / sigma
    k = int(np.argmin(np.linalg.norm(Pn, axis=1)))
    print(f"Anchor (closest to mean of {len(ids)} meshes): {ids[k]}.npz")
    return ids[k] + '.npz', cols


def main():
    parser = argparse.ArgumentParser(
        description="LAMP end-to-end pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)

    parser.add_argument('--mesh_dir', required=True)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--work_dir', default='pipeline_out')

    parser.add_argument('--n_surface', type=int, default=1_000_000)
    parser.add_argument('--n_sdf', type=int, default=1_000_000)

    parser.add_argument('--anchor_npz', default=None,
                        help='Anchor mesh (default: auto-pick closest to mean)')
    parser.add_argument('--anchor_epochs', type=int, default=500,
                        help='Half-epochs for anchor (doubled for first mesh = 1000)')
    parser.add_argument('--finetune_epochs', type=int, default=50)
    parser.add_argument('--finetune_lr', type=float, default=1e-5)
    parser.add_argument('--hidden_features', type=int, default=256)
    parser.add_argument('--hidden_layers', type=int, default=3)

    parser.add_argument('--csv_index_col', default='Experiment')
    parser.add_argument('--experiment_regex', default=r'styled_([A-Z]_\S+?_\d+)')
    parser.add_argument('--param_columns', nargs='+', default=None,
                        help='CSV columns to sweep (default: all numeric)')
    parser.add_argument('--n_steps', type=int, default=10)
    parser.add_argument('--extrapolate', type=float, default=1.0)
    parser.add_argument('--y_fraction', type=float, default=2.0 / 3.0,
                        help='Y_extent / X_extent of decode grid (cars 2/3, planes 1/3)')
    parser.add_argument('--symmetry_xy', action='store_true')
    parser.add_argument('--symmetry_y', action='store_true')

    parser.add_argument('--no_render', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    sdf_dir = os.path.join(args.work_dir, 'sdf_data')
    siren_dir = os.path.join(args.work_dir, 'siren_weights')
    sweep_dir = os.path.join(args.work_dir, 'sweeps')
    os.makedirs(args.work_dir, exist_ok=True)

    n_meshes = len(glob.glob(os.path.join(args.mesh_dir, '*.obj')))

    # 1. SDF sampling
    run([PYTHON, os.path.join(HERE, 'sample_sdf.py'),
         '--mesh_dir', args.mesh_dir, '--output_dir', sdf_dir,
         '--n_meshes', str(n_meshes),
         '--n_surface', str(args.n_surface),
         '--n_sdf', str(args.n_sdf),
         '--seed', str(args.seed), '--vis'],
        f"STEP 1: SDF sampling ({n_meshes} meshes)")

    # 2. Anchor + finetune
    anchor_npz = args.anchor_npz
    param_cols = args.param_columns
    if anchor_npz is None:
        anchor_npz, auto_cols = pick_anchor(
            args.mesh_dir, args.csv, args.csv_index_col,
            args.experiment_regex, args.param_columns)
        if param_cols is None:
            param_cols = auto_cols

    train_script = os.path.join(HERE, 'siren', 'experiment_scripts', 'train_sdf.py')
    common_train = ['--sdf_dir', sdf_dir, '--output_dir', siren_dir,
                    '--anchor_npz', anchor_npz,
                    '--hidden_features', str(args.hidden_features),
                    '--hidden_layers', str(args.hidden_layers),
                    '--extract_mesh', '--seed', str(args.seed),
                    '--y_fraction', str(args.y_fraction)]
    if args.symmetry_xy:
        common_train.append('--symmetry_xy')
    if args.symmetry_y:
        common_train.append('--symmetry_y')

    run([PYTHON, train_script, *common_train,
         '--n_meshes', '1', '--epochs', str(args.anchor_epochs)],
        f"STEP 2a: Anchor {anchor_npz} @ {2 * args.anchor_epochs} epochs")

    run([PYTHON, train_script, *common_train,
         '--epochs', str(args.finetune_epochs),
         '--lr', str(args.finetune_lr)],
        f"STEP 2b: Finetune the rest @ {args.finetune_epochs} ep, lr={args.finetune_lr}")

    # 3. Sweeps
    if param_cols is None:
        df = pd.read_csv(args.csv, index_col=args.csv_index_col)
        param_cols = [c for c in df.columns
                      if pd.api.types.is_numeric_dtype(df[c])
                      and df[c].notna().any()]
    print(f"\nSweeping {len(param_cols)} parameters: {param_cols}\n")

    sweep_script = os.path.join(HERE, 'siren', 'experiment_scripts', 'param_optimize.py')
    weight_dir = os.path.join(siren_dir, 'weights')
    for i, param in enumerate(param_cols):
        cmd = [PYTHON, sweep_script,
               '--weight_dir', weight_dir, '--csv', args.csv,
               '--csv_index_col', args.csv_index_col,
               '--experiment_regex', args.experiment_regex,
               '--param_columns', *param_cols,
               '--output_dir', sweep_dir,
               '--sweep', param,
               '--n_steps', str(args.n_steps),
               '--extrapolate', str(args.extrapolate),
               '--hidden_features', str(args.hidden_features),
               '--hidden_layers', str(args.hidden_layers),
               '--y_fraction', str(args.y_fraction),
               '--seed', str(args.seed)]
        if args.symmetry_xy:
            cmd.append('--symmetry_xy')
        if args.symmetry_y:
            cmd.append('--symmetry_y')
        if not args.no_render:
            cmd += ['--render', '--gif']
        run(cmd, f"STEP 3: Sweep {i + 1}/{len(param_cols)} — {param}")

    print(f"\n{'#' * 70}\n# LAMP pipeline complete")
    print(f"#   SDF data       : {sdf_dir}/")
    print(f"#   SIREN weights  : {weight_dir}/")
    print(f"#   Sweeps         : {sweep_dir}/")
    print(f"#   Parameters     : {len(param_cols)}\n{'#' * 70}")


if __name__ == '__main__':
    main()
