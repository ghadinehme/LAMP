<div align="center">

## LAMP: Data-Efficient Linear Affine Weight-Space Models for Parameter-Controlled 3D Shape Generation and Extrapolation

> Ghadi Nehme<sup>1</sup>, Yanxia Zhang<sup>2</sup>, Dule Shu<sup>2</sup>, Matt Klenk<sup>2</sup>, Faez Ahmed<sup>1</sup> <br>
> <sup>1</sup>Massachusetts Institute of Technology  
> <sup>2</sup>Toyota Research Institute

[![arXiv](https://img.shields.io/badge/arXiv-2510.22491-b31b1b.svg)](https://arxiv.org/abs/2510.22491) [![Project Page](https://img.shields.io/badge/Project-Website-green)](https://ghadinehme.github.io/lamp.github.io/)

</div>

<div align="center">

**🟩 Dataset range &nbsp;·&nbsp; 🟥 Extrapolation**

| | | | |
|:---:|:---:|:---:|:---:|
| <img src="assets/gifs/01_chr_front_bumper.gif" width="220"/> | <img src="assets/gifs/02_porsche_ramp.gif" width="220"/> | <img src="assets/gifs/03_supra_roof.gif" width="220"/> | <img src="assets/gifs/04_chr_length.gif" width="220"/> |
| **C-HR** · Front Bumper Curvature | **Porsche** · Ramp Angle | **Supra** · Roof Height | **C-HR** · Car Length |
| <img src="assets/gifs/05_porsche_front_bumper.gif" width="220"/> | <img src="assets/gifs/06_supra_ramp.gif" width="220"/> | <img src="assets/gifs/07_chr_roof.gif" width="220"/> | <img src="assets/gifs/08_supra_length.gif" width="220"/> |
| **Porsche** · Front Bumper Curvature | **Supra** · Ramp Angle | **C-HR** · Roof Height | **Supra** · Car Length |

*Single-parameter sweeps with ±100% extrapolation. The slider strip below each clip shows the swept parameter — the center 33% is the dataset range, the outer 33% on each side is extrapolation.*

</div>

---

## Introduction

**LAMP** (Linear Affine Mixing of Parametric shapes) is a data-efficient framework for **controllable, interpretable 3D shape generation**. Instead of training a single generator on a large dataset, LAMP overfits a small **signed-distance-function (SDF) decoder per exemplar** from a *shared anchor initialization* — the resulting weight vectors live close together in a common space. New geometries are then synthesized by solving a **parameter-constrained affine mixing problem** in that aligned weight space: each generated shape is a linear combination of the trained per-shape decoders, with the combination coefficients chosen so the decoded mesh satisfies user-specified parameter targets.

The result is a generator that works with **as few as 50 training shapes**, supports **safe extrapolation up to ±100% beyond the training parameter range**, and exposes a **linearity-mismatch safety metric** that detects when an extrapolation request has left the locally-valid regime.

---

## Key Features

- **Data-efficient.** Trains useful generators from **50 shapes**, vs. thousands required by conditional autoencoder / diffusion baselines.
- **Parameter-controlled.** Sweep any single parameter (length, roof height, ramp angle, …) or constrain multiple parameters simultaneously; LAMP solves an SLSQP affine combination over per-shape decoders.
- **Extrapolation that doesn't collapse.** Smooth, plausible geometries up to **±100% beyond the observed parameter range**.
- **Safety metric.** Linearity-mismatch score flags degenerate extrapolations *before* you commit to them.
- **Performance-guided optimization.** Fix shape parameters, optimize a physics surrogate (e.g. drag coefficient) over the weight-space simplex.
- **Domain-agnostic.** Validated on **DrivAerNet++** (sedans), industry-styled vehicles (C-HR / Porsche / Supra), and **BlendedNet** (blended-wing-body aircraft).

---

## Method

<div align="center">
  <img src="assets/main-figure.png" width="900"/>
</div>

Three stages: **(I)** overfit a per-mesh SIREN SDF decoder from a shared anchor initialization so the per-shape weight vectors live close together in a common space; **(II)** solve an SLSQP affine combination over those weight vectors to satisfy a parameter target; **(III)** decode the blended SIREN with marching cubes.

---

## Installation

```bash
conda create -n lamp python=3.10 && conda activate lamp
pip install -r requirements.txt
```

`pysdf` and `warp-lang` are used for GPU-accelerated SDF sampling. CUDA is recommended for both SDF sampling and SIREN training.

---

## Quick Start

LAMP is a three-stage pipeline. Each stage has a standalone script, and `run_pipeline.py` chains all three with a single command.

### Input format

Two things are required per dataset:

1. **A folder of `.obj` meshes** under e.g. `input_meshes/MyDataset/`. Each file's basename (minus the extension) is its *experiment ID*.
2. **A CSV of per-mesh parameters**, indexed by experiment ID.

### One-command pipeline

```bash
# Cars — DrivAerNet-style CSV indexed by "Experiment"
python run_pipeline.py \
  --mesh_dir input_meshes/MyCars \
  --csv DrivAerNet_ParametricData.csv \
  --work_dir pipeline_out/MyCars
```

This runs SDF sampling, auto-picks the median anchor (mesh whose parameters are closest to the per-dataset mean), trains it from scratch at 1000 epochs, finetunes every other mesh at 50 epochs / lr=1e-5, then sweeps every numeric column of the CSV at ±100% extrapolation.

### Or call each stage manually

#### 1. SDF sampling

Generates 1 M surface points + 1 M importance-sampled SDF query points per mesh, saved as `.npz`.

```bash
python sample_sdf.py \
  --mesh_dir input_meshes/MyDataset \
  --output_dir pipeline_out/MyDataset/sdf_data \
  --n_meshes 50 --seed 42 --vis
```

#### 2. SIREN overfit & finetune

A 3×256 SIREN MLP is overfit to **one anchor mesh** for 1000 epochs from scratch, then every remaining mesh is **finetuned for 25 epochs at lr=1e-5** initialized from the anchor weights.

```bash
# 1000-epoch anchor — typically the mesh whose parameters are closest to the per-dataset mean
python siren/experiment_scripts/train_sdf.py \
  --sdf_dir pipeline_out/MyDataset/sdf_data \
  --output_dir pipeline_out/MyDataset/siren_weights \
  --anchor_npz <anchor>.npz --n_meshes 1 --epochs 500 \
  --extract_mesh --seed 42

# Finetune the rest
python siren/experiment_scripts/train_sdf.py \
  --sdf_dir pipeline_out/MyDataset/sdf_data \
  --output_dir pipeline_out/MyDataset/siren_weights \
  --anchor_npz <anchor>.npz --epochs 25 --lr 1e-5 \
  --extract_mesh --seed 42
```

#### 3. Parameter sweeps

Each per-parameter sweep solves the SLSQP affine combination, decodes the blended SIREN with marching cubes, and emits OBJ + PNG render + bouncing GIF.

```bash
python siren/experiment_scripts/param_optimize.py \
  --weight_dir pipeline_out/MyDataset/siren_weights/weights \
  --csv DrivAerNet_ParametricData.csv \
  --output_dir pipeline_out/MyDataset/sweeps \
  --sweep A_Car_Length --n_steps 10 --extrapolate 1.0 \
  --render --gif --seed 42
```

Available modes: `--sweep PARAM` (sweep one parameter min→max) or `--target PARAM=VAL …` (solve for an exact target).

#### 4. Post-hoc multi-view renders (optional)

After the sweeps finish, render front + side views and bouncing GIFs for each sweep:

```bash
python render_sweeps_front_side.py --cars MyDataset
```

---

## Output Layout

```
pipeline_out/<dataset>/
├── sdf_data/                          # one .npz per mesh + sampling_summary.json
├── siren_weights/
│   ├── weights/<name>.pth             # per-mesh SIREN state dicts
│   ├── weights/<name>_flat.pt         # flattened weight vector for downstream analysis
│   └── meshes/<name>.obj              # marching-cubes mesh from the trained SIREN
└── sweeps/sweep_<PARAM>/
    ├── step_NNN_<PARAM>_<value>.obj   # per-step decoded mesh
    ├── step_NNN_*.png                 # 3/4 / front / side renders
    ├── cross_{X,Y,Z}/*.png            # SDF cross-section contour plots
    └── sweep_<PARAM>.gif              # bouncing animation
```

---

## Pairwise Interpolation

To interpolate between two trained meshes (linear in weight space):

```bash
python siren/experiment_scripts/interpolate_weights.py \
  --weight_a pipeline_out/MyDataset/siren_weights/weights/<A>.pth \
  --weight_b pipeline_out/MyDataset/siren_weights/weights/<B>.pth \
  --output_dir interpolation_out --n_steps 10 --render --gif
```

---

## More from this line of work

| Project | Links |
|---|---|
| 🤖 **[RoboBuilder](https://github.com/ghadinehme/RoboBuilder)**: coding agents design robots that are built and tested in the real world | [project page](https://ghadinehme.com/robobuilder.github.io/) |
| 📐 **[StepCAD](https://github.com/ghadinehme/StepCAD)** (NeurIPS 2026): mesh → editable CAD with an LLM policy + tree search | [project page](https://ghadinehme.com/stepcad.github.io/) |
| 🎬 **[VideoCAD](https://github.com/ghadinehme/VideoCAD)** (NeurIPS 2025): learning CAD UI interactions from 41K+ videos | [project page](https://ghadinehme.com/videocad.github.io/) |
| 🔧 **[CADFit](https://github.com/ghadinehme/CADFit)** (ICML 2026): precise mesh → CAD with hybrid optimization | [project page](https://ghadinehme.com/cadfit.github.io/) |

Follow updates: [ghadinehme.com](https://ghadinehme.com) · [X @GhadiNehme123](https://x.com/GhadiNehme123) · [LinkedIn](https://www.linkedin.com/in/ghadi-nehme/)

---

## Citation

If you find our work helpful, please consider citing:

```bibtex
@inproceedings{nehme2025lamp,
  title={LAMP: Data-Efficient Linear Affine Weight-Space Models for Parameter-Controlled 3D Shape Generation and Extrapolation},
  author={Nehme, Ghadi and Zhang, Yanxia and Shu, Dule and Klenk, Matt and Ahmed, Faez},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year={2026}
}
```

---

## Contact

For questions, issues, or collaboration: `ghadi@mit.edu`

---
