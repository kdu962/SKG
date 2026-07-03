# Rdkit import should be first, do not move it.
try:
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    from rdkit.Geometry import Point3D
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError("generate_from_sdf.py requires RDKit to read and write SDF files.") from exc

import argparse
import os
import pickle
import random
import time
from os.path import join

import numpy as np
import torch

import utils
from configs.datasets_config import get_dataset_info
from qm9 import dataset
from qm9.analyze import analyze_stability_for_molecules
from qm9.models import get_model
from qm9.sampling import sample
from qm9.utils import compute_mean_mad
from qm9 import visualizer as qm9_visualizer


def load_sdf_molecule(sdf_path, mol_index=0, sanitize=False, remove_h=True):
    if not os.path.exists(sdf_path):
        raise FileNotFoundError(f"SDF file not found: {sdf_path}")

    supplier = Chem.SDMolSupplier(sdf_path, sanitize=sanitize, removeHs=False)
    mols = [mol for mol in supplier if mol is not None]
    if not mols:
        raise ValueError(f"No valid molecule found in {sdf_path}")
    if mol_index < 0 or mol_index >= len(mols):
        raise IndexError(f"mol_index={mol_index} out of range; file contains {len(mols)} molecules")

    mol = mols[mol_index]
    if remove_h:
        mol = Chem.RemoveHs(mol, sanitize=sanitize)
    if mol.GetNumConformers() == 0:
        raise ValueError("Selected molecule has no 3D conformer coordinates.")
    return mol


def build_skeleton_from_mol(mol, device, mode="graph"):
    if mode == "graph":
        graph = utils.molecule_to_sklenton(mol)
        coords = [
            graph.nodes[node]["coords"]
            for node in graph.nodes
            if "coords" in graph.nodes[node]
        ]
        if not coords:
            raise ValueError("Skeleton extraction returned no coordinates.")
        coords = np.asarray(coords, dtype=np.float32)
    elif mode == "atoms":
        conformer = mol.GetConformer(0)
        coords = []
        for atom_idx in range(conformer.GetNumAtoms()):
            pos = conformer.GetAtomPosition(atom_idx)
            coords.append([pos.x, pos.y, pos.z])
        coords = np.asarray(coords, dtype=np.float32)
    else:
        raise ValueError("skeleton_mode must be either 'graph' or 'atoms'")

    coords = coords - coords.mean(axis=0, keepdims=True)
    return torch.tensor(coords, device=device, dtype=torch.float32)


def save_molecules_as_sdf(molecules, dataset_info, out_dir, prefix="mol", infer_bonds=True, total_charge=0):
    os.makedirs(out_dir, exist_ok=True)
    atom_decoder = dataset_info["atom_decoder"]
    combined_path = join(out_dir, f"{prefix}_all.sdf")
    combined_writer = Chem.SDWriter(combined_path)
    written = 0

    for mol_idx in range(molecules["x"].size(0)):
        x = molecules["x"][mol_idx]
        one_hot = molecules["one_hot"][mol_idx]
        node_mask = molecules["node_mask"][mol_idx]
        mask = node_mask.squeeze(-1).bool() if node_mask.dim() == 2 else node_mask.bool()

        x = x[mask]
        one_hot = one_hot[mask]
        atom_indices = torch.argmax(one_hot, dim=1).cpu().tolist()

        rw_mol = Chem.RWMol()
        conf = Chem.Conformer(len(atom_indices))
        for atom_pos, atom_idx in enumerate(atom_indices):
            rw_mol.AddAtom(Chem.Atom(str(atom_decoder[atom_idx])))
            px, py, pz = x[atom_pos].cpu().numpy()
            conf.SetAtomPosition(atom_pos, Point3D(float(px), float(py), float(pz)))

        mol = rw_mol.GetMol()
        mol.AddConformer(conf, assignId=True)
        mol.SetProp("_Name", f"{prefix}_{mol_idx:04d}")

        if infer_bonds:
            try:
                rdDetermineBonds.DetermineBonds(
                    mol,
                    charge=total_charge,
                    allowChargedFragments=True,
                    embedChiral=True,
                )
                Chem.SanitizeMol(mol)
            except Exception as exc:
                print(f"[warning] bond inference failed for {prefix}_{mol_idx:04d}: {exc}")

        item_path = join(out_dir, f"{prefix}_{mol_idx:04d}.sdf")
        writer = Chem.SDWriter(item_path)
        writer.write(mol)
        writer.close()
        combined_writer.write(mol)
        written += 1

    combined_writer.close()
    return written, combined_path


def load_model(eval_args):
    args_path = join(eval_args.model_path, f"args_{eval_args.checkpoint}.pickle")
    with open(args_path, "rb") as f:
        args = pickle.load(f)

    if not hasattr(args, "normalization_factor"):
        args.normalization_factor = 1
    if not hasattr(args, "aggregation_method"):
        args.aggregation_method = "sum"

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if args.cuda else "cpu")
    args.device = device
    utils.create_folders(args)

    dataloaders, _ = dataset.retrieve_dataloaders(args)
    dataset_info = get_dataset_info(args.dataset, args.remove_h)
    model, nodes_dist, prop_dist = get_model(args, device, dataset_info, dataloaders["train"])

    if prop_dist is not None:
        property_norms = compute_mean_mad(dataloaders, args.conditioning, args.dataset)
        prop_dist.set_normalizer(property_norms)

    ckpt_name = (
        f"generative_model_ema_{eval_args.checkpoint}.npy"
        if args.ema_decay > 0
        else f"generative_model_{eval_args.checkpoint}.npy"
    )
    state_dict = torch.load(join(eval_args.model_path, ckpt_name), map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return args, model, nodes_dist, prop_dist, dataset_info, device


def main():
    parser = argparse.ArgumentParser(description="Generate molecules guided by a skeleton extracted from an SDF file.")
    parser.add_argument("--model_path", type=str, default="outputs/edm_geom_drugs")
    parser.add_argument("--checkpoint", type=int, default=220)
    parser.add_argument("--sdf_path", type=str, required=True)
    parser.add_argument("--mol_index", type=int, default=0)
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--batch_size_gen", type=int, default=100)
    parser.add_argument("--guidance_method", type=str, default="chamfer",
                        choices=["none", "chamfer", "overlap", "uniguide"])
    parser.add_argument("--skeleton_mode", type=str, default="graph", choices=["graph", "atoms"])
    parser.add_argument("--mesh_path", type=str, default=None,
                        help="Required only for guidance_method=uniguide.")
    parser.add_argument("--out_dir", type=str, default="generated_from_sdf")
    parser.add_argument("--save_to_xyz", type=eval, default=True)
    parser.add_argument("--infer_bonds", type=eval, default=True)
    parser.add_argument("--sanitize_sdf", type=eval, default=False)
    parser.add_argument("--seed", type=int, default=2026)
    eval_args = parser.parse_args()

    random.seed(eval_args.seed)
    np.random.seed(eval_args.seed)
    torch.manual_seed(eval_args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(eval_args.seed)

    args, generative_model, _, prop_dist, dataset_info, device = load_model(eval_args)

    remove_h = not dataset_info.get("with_h", True)
    mol = load_sdf_molecule(
        eval_args.sdf_path,
        mol_index=eval_args.mol_index,
        sanitize=eval_args.sanitize_sdf,
        remove_h=remove_h,
    )
    atom_count = mol.GetNumAtoms()
    if atom_count > dataset_info["max_n_nodes"]:
        raise ValueError(
            f"Reference atom count {atom_count} exceeds model max_n_nodes={dataset_info['max_n_nodes']}"
        )

    skeleton = build_skeleton_from_mol(mol, device, mode=eval_args.skeleton_mode)
    mesh_data = None
    if eval_args.guidance_method == "uniguide":
        if eval_args.mesh_path is None:
            raise ValueError("--mesh_path is required for guidance_method=uniguide")
        with open(eval_args.mesh_path, "rb") as f:
            mesh_data = pickle.load(f)

    os.makedirs(eval_args.out_dir, exist_ok=True)
    xyz_dir = join(eval_args.out_dir, "xyz")
    molecules = {"one_hot": [], "x": [], "node_mask": []}
    start = time.time()

    if eval_args.n_samples % eval_args.batch_size_gen != 0:
        raise ValueError("n_samples must be divisible by batch_size_gen")

    for batch_idx in range(eval_args.n_samples // eval_args.batch_size_gen):
        nodesxsample = torch.full(
            (eval_args.batch_size_gen,),
            atom_count,
            device=device,
            dtype=torch.long,
        )
        one_hot, charges, x, node_mask = sample(
            args,
            device,
            generative_model,
            dataset_info,
            prop_dist=prop_dist,
            nodesxsample=nodesxsample,
            skeleton=skeleton,
            mesh_data=mesh_data,
            guidance_method=eval_args.guidance_method,
        )

        molecules["one_hot"].append(one_hot.detach().cpu())
        molecules["x"].append(x.detach().cpu())
        molecules["node_mask"].append(node_mask.detach().cpu())

        if eval_args.save_to_xyz:
            qm9_visualizer.save_xyz_file(
                xyz_dir + os.sep,
                one_hot,
                charges,
                x,
                dataset_info,
                id_from=batch_idx * eval_args.batch_size_gen,
                name="sample",
                node_mask=node_mask,
            )

        done = (batch_idx + 1) * eval_args.batch_size_gen
        print(f"{done}/{eval_args.n_samples} generated, {(time.time() - start) / done:.2f} sec/sample")

    molecules = {key: torch.cat(value, dim=0) for key, value in molecules.items()}
    torch.save(molecules, join(eval_args.out_dir, "generated.pt"))
    stability_dict, rdkit_metrics = analyze_stability_for_molecules(molecules, dataset_info)
    print(stability_dict)
    if rdkit_metrics is not None:
        validity, uniqueness, novelty = rdkit_metrics[0]
        print(f"Validity {validity:.4f}, Uniqueness {uniqueness:.4f}, Novelty {novelty:.4f}")

    written, combined_path = save_molecules_as_sdf(
        molecules,
        dataset_info,
        join(eval_args.out_dir, "sdf"),
        prefix="sample",
        infer_bonds=eval_args.infer_bonds,
    )
    print(f"Wrote {written} SDF molecules to {combined_path}")
    print(f"Reference atom count used for every sample: {atom_count}")
    print(f"Skeleton points: {tuple(skeleton.shape)}")


if __name__ == "__main__":
    main()
