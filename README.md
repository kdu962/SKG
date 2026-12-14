# Skeleton-Guided E(3) Diffusion for 3D Molecule Generation

This project is based on EDM, the E(3) Equivariant Diffusion Model for 3D molecule generation. The current codebase adds skeleton-guided and mesh-guided sampling on top of the original diffusion sampler.

The main experiment entry point is `eval_analyze.py`. For generating molecules from a user-provided example SDF file, use `generate_from_sdf.py`.

## Environment

Use Python 3.8+ and a conda environment. RDKit is required for reading and writing SDF files and for molecule metrics.

```bash
conda create -n edm-mol python=3.8 -y
conda activate edm-mol
conda install -c conda-forge rdkit -y
pip install -r requirements.txt
pip install -e .
```

If you use a GPU, install the PyTorch build that matches your CUDA version.

## Guidance Methods

The sampling method is controlled by `guidance_method` in `equivariant_diffusion/en_diffusion.py`.

| `guidance_method` | Function | Description                    |
| --- | --- |--------------------------------|
| `none` | no guidance function | Original EDM sampling          |
| `chamfer` | `guidence_with_skeleton` | Soft Chamfer distance guidance |
| `overlap` | `guidence_with_skeleton_tanimoto` | Overlap Volume guidance        |
| `uniguide` | `guidence_with_mesh` | Mesh-based UniGuide sampling   |

The function names keep the spelling used in the existing code: `guidence_*`.

## Main Experiment: eval_analyze.py

`eval_analyze.py` is the main experiment script. It loads the trained model, MOSES test molecules, atom-count distributions, and mesh data, then generates molecules for each `data_id`.

Basic usage:

```bash
python eval_analyze.py \
  --model_path outputs/edm_geom_drugs \
  --n_samples 100 \
  --batch_size_gen 100 \
  --guidance_method chamfer \
  --output_dir eval_analyze_chamfer
```

Run the three guided sampling experiments:

```bash
python eval_analyze.py --guidance_method chamfer  --output_dir eval_analyze_chamfer
python eval_analyze.py --guidance_method overlap  --output_dir eval_analyze_overlap
python eval_analyze.py --guidance_method uniguide --output_dir eval_analyze_uniguide
```

Outputs:

- Per-case result files: `<output_dir>/result_<data_id>.pt`
- Optional XYZ files: `outputs/edm_geom_drugs/eval/analyzed_molecules/`
- Console metrics: stability, validity, uniqueness, novelty

Main arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `--model_path` | `outputs/edm_geom_drugs` | Model directory |
| `--n_samples` | `100` | Number of generated molecules per test molecule |
| `--batch_size_gen` | `100` | Generation batch size; must divide `n_samples` |
| `--save_to_xyz` | `True` | Whether to save XYZ files |
| `--guidance_method` | `chamfer` | One of `none`, `chamfer`, `overlap`, `uniguide` |
| `--output_dir` | `eval_analyze_<guidance_method>` | Directory for `.pt` results |

## Generate From an Example SDF

Use `generate_from_sdf.py` to generate molecules from a user-provided SDF file. The script reads the selected molecule, extracts a skeleton, and generates new molecules guided by that skeleton.

The number of atoms used for generation is exactly the number of atoms in the example molecule after applying the dataset hydrogen policy:

- If the loaded model uses a no-H dataset such as MOSES, hydrogens are removed from the input SDF before counting atoms.
- If the loaded model uses a with-H dataset, hydrogens are kept.

This keeps the generated node count consistent with the model's training configuration.

Chamfer skeleton guidance:

```bash
python generate_from_sdf.py \
  --model_path outputs/edm_geom_drugs \
  --checkpoint 220 \
  --sdf_path C41.sdf \
  --mol_index 0 \
  --n_samples 100 \
  --batch_size_gen 100 \
  --guidance_method chamfer \
  --skeleton_mode graph \
  --out_dir generated_from_sdf/C41_chamfer
```

Overlap / Tanimoto skeleton guidance:

```bash
python generate_from_sdf.py \
  --model_path outputs/edm_geom_drugs \
  --checkpoint 220 \
  --sdf_path C41.sdf \
  --guidance_method overlap \
  --out_dir generated_from_sdf/C41_overlap
```

UniGuide / mesh guidance:

```bash
python generate_from_sdf.py \
  --model_path outputs/edm_geom_drugs \
  --checkpoint 220 \
  --sdf_path C41.sdf \
  --guidance_method uniguide \
  --mesh_path mesh.pkl \
  --out_dir generated_from_sdf/C41_uniguide
```

Outputs:

- `<out_dir>/generated.pt`: generated tensors with `one_hot`, `x`, and `node_mask`
- `<out_dir>/xyz/`: generated XYZ coordinate files
- `<out_dir>/sdf/sample_0000.sdf`, etc.: generated SDF files
- `<out_dir>/sdf/sample_all.sdf`: combined multi-molecule SDF file

Main arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `--sdf_path` | required | Input example SDF file |
| `--mol_index` | `0` | Molecule index inside the SDF file |
| `--checkpoint` | `220` | Loads `args_<checkpoint>.pickle` and the matching model weights |
| `--guidance_method` | `chamfer` | One of `none`, `chamfer`, `overlap`, `uniguide` |
| `--skeleton_mode` | `graph` | `graph` uses `utils.molecule_to_sklenton`; `atoms` uses all atom coordinates |
| `--mesh_path` | `None` | Required for `uniguide` |
| `--infer_bonds` | `True` | Use RDKit to infer bonds from 3D coordinates |
| `--sanitize_sdf` | `False` | Whether to sanitize the input SDF when reading it |

## Code Provenance and Repository Organization

This repository builds on the publicly released EDM
(E(3) Equivariant Diffusion Model) codebase.

The original EDM components are retained as the
underlying diffusion framework, while the SKG-specific
contributions include the implementation of external
geometric guidance objectives and their integration
into the sampling procedure.

The main components relevant to this paper are:

- `eval_analyze.py`: Main experimental evaluation.
- `generate_from_sdf.py`: Molecular generation from
  user-provided molecular structures.
- `equivariant_diffusion/`: Diffusion model and
  sampling implementation, including SKG guidance.
- `utils.py`: Molecular sketch extraction and
  related utilities.