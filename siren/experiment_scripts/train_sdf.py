"""Overfit a SIREN MLP to each precomputed SDF sample.

For each .npz in sdf_training_data/ (produced by sample_sdf.py):
  1. Load precomputed (query_points, sdf) pairs
  2. Train a SIREN MLP to regress the SDF field
  3. Optionally extract mesh via marching cubes
  4. Save trained weights (.pth) and flattened weight vector

Usage:
    python siren/experiment_scripts/train_sdf.py
    python siren/experiment_scripts/train_sdf.py --epochs 500 --lr 1e-4
    python siren/experiment_scripts/train_sdf.py --n_meshes 5 --extract_mesh
    python siren/experiment_scripts/train_sdf.py --hidden_features 512 --hidden_layers 4
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import skimage.measure
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ======================================================================
# SIREN Architecture (Sitzmann et al., NeurIPS 2020)
# ======================================================================

class SineLayer(nn.Module):
    """Linear layer with sine activation and SIREN initialization."""

    def __init__(self, in_features, out_features, omega_0=30.0, is_first=False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights(is_first)

    def _init_weights(self, is_first):
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1 / self.linear.in_features,
                                             1 / self.linear.in_features)
            else:
                bound = np.sqrt(6 / self.linear.in_features) / self.omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class SirenMLP(nn.Module):
    """SIREN MLP for SDF regression.

    Input:  (B, 3)  coordinates in [-1, 1]^3
    Output: (B, 1)  signed distance
    """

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
        with torch.no_grad():
            bound = np.sqrt(6 / hidden_features) / omega_hidden
            self.final_layer.weight.uniform_(-bound, bound)

    def forward(self, coords):
        """Accept (B, 3) tensor — returns (B, 1) SDF."""
        return self.final_layer(self.net(coords))


# ======================================================================
# Dataset: loads precomputed SDF from .npz
# ======================================================================

class SDFDataset(Dataset):
    """Load precomputed SDF training data from a single .npz file."""

    def __init__(self, npz_path, batch_size=8192):
        data = np.load(npz_path)
        self.coords = torch.from_numpy(data['query_points']).float()
        self.sdf = torch.from_numpy(data['sdf']).float().unsqueeze(-1)
        self.batch_size = batch_size
        self.n_points = len(self.coords)

    def __len__(self):
        return self.n_points // self.batch_size

    def __getitem__(self, idx):
        indices = torch.randint(0, self.n_points, (self.batch_size,))
        return self.coords[indices], self.sdf[indices]


# ======================================================================
# Mesh extraction via marching cubes
# ======================================================================

@torch.no_grad()
def extract_mesh(model, output_path, resolution=256, max_batch=64**3,
                 symmetry_y=True, symmetry_xy=False, y_fraction=2.0/3.0):
    """Run marching cubes on the SIREN SDF field. Y is squashed so Y_extent = y_fraction * X_extent (default 2/3 for cars)."""
    model.eval()
    device = next(model.parameters()).device

    # X, Z span [-1, 1]; Y is multiplied by y_fraction.
    y_scale = y_fraction
    voxel_origin = np.array([-1.0, -1.0, -1.0])
    voxel_size = 2.0 / (resolution - 1)
    N = resolution

    overall_index = torch.arange(0, N ** 3, dtype=torch.long)
    samples = torch.zeros(N ** 3, 4)
    samples[:, 2] = overall_index % N
    samples[:, 1] = (overall_index // N) % N
    samples[:, 0] = (overall_index // N // N) % N
    samples[:, 0] = samples[:, 0] * voxel_size + voxel_origin[0]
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
        sdf_values = (sdf_values + torch.flip(sdf_values, [2])) / 2.0

    sdf_np = sdf_values.numpy()
    try:
        verts, faces, normals, _ = skimage.measure.marching_cubes(
            sdf_np, level=0,
            spacing=[voxel_size, voxel_size * y_scale, voxel_size])
    except ValueError:
        print("    Marching cubes failed (no zero crossing)")
        return None, None

    verts += voxel_origin
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    # Save as OBJ
    obj_path = output_path + '.obj'
    with open(obj_path, 'w') as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

    return verts, faces


# ======================================================================
# Training one mesh
# ======================================================================

def train_one_mesh(npz_path, output_dir, args, init_state_dict=None,
                   n_epochs=None):
    """Train a SIREN MLP on one .npz SDF sample.

    If init_state_dict is provided, the model is initialized with those
    weights (finetuning from the first mesh).
    """
    if n_epochs is None:
        n_epochs = args.epochs
    name = os.path.splitext(os.path.basename(npz_path))[0]
    checkpoint_path = os.path.join(output_dir, 'weights', f'{name}.pth')

    if os.path.exists(checkpoint_path) and not args.overwrite:
        print(f"  Skipping (checkpoint exists)")
        return None

    dataset = SDFDataset(npz_path, batch_size=args.batch_size)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True,
                            num_workers=0, pin_memory=True)

    model = SirenMLP(
        in_features=3,
        hidden_features=args.hidden_features,
        hidden_layers=args.hidden_layers,
        omega_0=args.omega_0,
    ).cuda()

    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)
        print(f"  Initialized from first mesh weights")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model: {args.hidden_layers}x{args.hidden_features}, "
          f"{n_params:,} params")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=30, factor=0.5, min_lr=1e-6)

    best_loss = float('inf')
    t0 = time.time()

    pbar = tqdm(range(n_epochs), desc=f"  {name}", leave=True)
    for epoch in pbar:
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for coords, gt_sdf in dataloader:
            coords = coords.squeeze(0).cuda().requires_grad_(True)
            gt_sdf = gt_sdf.squeeze(0).cuda()

            pred_sdf = model(coords)

            # L1 SDF regression
            sdf_l1 = torch.abs(pred_sdf - gt_sdf).mean()

            # Eikonal: ||grad(SDF)|| = 1
            gradient = torch.autograd.grad(
                pred_sdf, coords,
                grad_outputs=torch.ones_like(pred_sdf),
                create_graph=True)[0]
            eikonal = (gradient.norm(dim=-1) - 1.0).pow(2).mean()

            loss = sdf_l1 + args.eikonal_weight * eikonal

            optimizer.zero_grad()
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.clip_grad)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        scheduler.step(avg_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss

        lr_now = optimizer.param_groups[0]['lr']
        pbar.set_postfix(loss=f"{avg_loss:.5f}", best=f"{best_loss:.5f}",
                         lr=f"{lr_now:.1e}")

    total_time = time.time() - t0

    # Save model weights
    os.makedirs(os.path.join(output_dir, 'weights'), exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)

    # Save flattened weight vector (for downstream diffusion / analysis)
    with torch.no_grad():
        flat = torch.cat([p.cpu().flatten() for p in model.parameters()])
    flat_path = os.path.join(output_dir, 'weights', f'{name}_flat.pt')
    torch.save(flat, flat_path)
    print(f"  Saved weights -> {checkpoint_path}  "
          f"(flat: {flat.shape[0]:,} dims)")

    # Extract mesh
    if args.extract_mesh:
        mesh_dir = os.path.join(output_dir, 'meshes')
        mesh_path = os.path.join(mesh_dir, name)
        verts, faces = extract_mesh(
            model, mesh_path, resolution=args.mesh_resolution,
            symmetry_y=args.symmetry_y, symmetry_xy=args.symmetry_xy,
            y_fraction=args.y_fraction)
        if verts is not None:
            print(f"  Mesh -> {mesh_path}.obj  "
                  f"(V={len(verts)}, F={len(faces)})")

    return {
        'name': name,
        'final_loss': float(avg_loss),
        'best_loss': float(best_loss),
        'n_params': n_params,
        'n_flat': int(flat.shape[0]),
        'time_seconds': float(total_time),
    }


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Overfit SIREN MLP on precomputed SDF samples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)

    parser.add_argument('--sdf_dir', default='sdf_training_data',
                        help='Directory with .npz SDF files')
    parser.add_argument('--output_dir', default='siren_overfitting',
                        help='Output directory')
    parser.add_argument('--n_meshes', type=int, default=None,
                        help='Number of meshes (default: all)')

    # Architecture
    parser.add_argument('--hidden_features', type=int, default=256)
    parser.add_argument('--hidden_layers', type=int, default=3)
    parser.add_argument('--omega_0', type=float, default=30.0)

    # Training
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--batch_size', type=int, default=8192)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--eikonal_weight', type=float, default=0.1)
    parser.add_argument('--clip_grad', type=float, default=1.0)
    parser.add_argument('--print_every', type=int, default=50)

    # Mesh extraction
    parser.add_argument('--extract_mesh', action='store_true')
    parser.add_argument('--mesh_resolution', type=int, default=256)
    parser.add_argument('--symmetry_y', action='store_true',
                        help='Mirror across XZ plane (flip Y axis)')
    parser.add_argument('--symmetry_xy', action='store_true',
                        help='Mirror across XY plane (flip Z axis)')
    parser.add_argument('--y_fraction', type=float, default=2.0/3.0,
                        help='Y_extent / X_extent ratio (default 2/3 cars, '
                             'use 1/3 for planes)')

    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--anchor_npz', type=str, default=None,
                        help='Path or basename of the .npz to use as the '
                             'from-scratch anchor mesh (default: first sorted)')

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    npz_files = sorted(glob.glob(os.path.join(args.sdf_dir, '*.npz')))
    if not npz_files:
        print(f"No .npz files in {args.sdf_dir}")
        sys.exit(1)

    if args.anchor_npz is not None:
        anchor_base = os.path.basename(args.anchor_npz)
        match = next((f for f in npz_files
                      if os.path.basename(f) == anchor_base), None)
        if match is None:
            print(f"Anchor {anchor_base} not found in {args.sdf_dir}")
            sys.exit(1)
        npz_files.remove(match)
        npz_files.insert(0, match)
        print(f"Anchor (from-scratch): {os.path.basename(match)}")

    if args.n_meshes is not None:
        npz_files = npz_files[:args.n_meshes]

    print(f"SIREN SDF Overfitting")
    print(f"  Data:  {args.sdf_dir} ({len(npz_files)} meshes)")
    print(f"  Arch:  SIREN {args.hidden_layers}x{args.hidden_features}, "
          f"omega_0={args.omega_0}")
    print(f"  Train: {args.epochs} epochs, lr={args.lr}, "
          f"batch={args.batch_size}, eikonal={args.eikonal_weight}")
    print(f"  Output: {args.output_dir}")
    print()

    os.makedirs(args.output_dir, exist_ok=True)
    results = []
    first_state_dict = None
    t_start = time.time()

    for i, npz_path in enumerate(tqdm(npz_files, desc="Meshes")):
        name = os.path.splitext(os.path.basename(npz_path))[0]
        is_first = (i == 0)
        tag = "overfit" if is_first else "finetune"
        n_epochs = args.epochs * 2 if is_first else args.epochs
        tqdm.write(f"[{i+1}/{len(npz_files)}] {name}  ({tag}, {n_epochs} epochs)")
        stats = train_one_mesh(
            npz_path, args.output_dir, args,
            init_state_dict=None if is_first else first_state_dict,
            n_epochs=n_epochs)
        if stats is not None:
            results.append(stats)
            if is_first:
                # Load saved weights to use as init for all subsequent meshes
                ckpt_path = os.path.join(
                    args.output_dir, 'weights', f'{name}.pth')
                first_state_dict = torch.load(ckpt_path,
                                              map_location='cuda')
        elif is_first:
            # First mesh was skipped (already trained); load its weights so
            # subsequent meshes still initialize from it for finetuning.
            ckpt_path = os.path.join(
                args.output_dir, 'weights', f'{name}.pth')
            if os.path.exists(ckpt_path):
                first_state_dict = torch.load(ckpt_path,
                                              map_location='cuda')
                tqdm.write(f"  Loaded existing first-mesh weights as finetune init")

    total_time = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"Done. {len(results)} meshes trained in {total_time:.0f}s")
    if results:
        avg_loss = np.mean([r['best_loss'] for r in results])
        print(f"  Average best loss: {avg_loss:.6f}")

    summary_path = os.path.join(args.output_dir, 'training_summary.json')
    with open(summary_path, 'w') as f:
        json.dump({'args': vars(args), 'results': results,
                   'total_time_seconds': total_time}, f, indent=2)
    print(f"  Summary: {summary_path}")


if __name__ == '__main__':
    main()
