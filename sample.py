# Rdkit import should be first, do not move it
try:
    from rdkit import Chem
except ModuleNotFoundError:
    pass

import utils
import argparse
from qm9 import dataset
from qm9.models import get_model
import os
from equivariant_diffusion.utils import (
    assert_mean_zero_with_mask,
    remove_mean_with_mask,
    assert_correctly_masked
)
import torch
import time
import pickle
from configs.datasets_config import get_dataset_info
from os.path import join
from qm9.sampling import sample
from qm9.analyze import analyze_stability_for_molecules
from qm9.utils import prepare_context, compute_mean_mad
from qm9 import visualizer as qm9_visualizer
import qm9.losses as losses
import numpy as np
from configs.datasets_config import moses_no_h
import random

try:
    from qm9 import rdkit_functions
except ModuleNotFoundError:
    print('Not importing rdkit functions.')

from rdkit.Chem import rdDetermineBonds
from rdkit.Geometry import Point3D


def check_mask_correct(variables, node_mask):
    for variable in variables:
        assert_correctly_masked(variable, node_mask)


def sample_nodes_near_reference(
    ref_atom_num,
    batch_size,
    device,
    window=None,
    std=1.0,
    min_nodes=1
):
    """
    在原分子原子数 ref_atom_num 附近离散采样节点数。
    例如 ref=24, window=3 -> 候选为 [21,22,23,24,25,26,27]
    并用高斯权重让越靠近 ref 的值概率越高。
    """
    ref_atom_num = int(ref_atom_num)
    if window is None or window < 0:
        # 自动窗口：取原子数的 10%，至少 2
        window = max(2, int(round(ref_atom_num * 0.1)))

    low = max(min_nodes, ref_atom_num - window)
    high = max(low, ref_atom_num + window)

    candidates = torch.arange(low, high + 1, device=device, dtype=torch.long)

    if len(candidates) == 1:
        return candidates.repeat(batch_size)

    if std is None or std <= 0:
        probs = torch.ones(len(candidates), device=device, dtype=torch.float32)
        probs = probs / probs.sum()
    else:
        delta = candidates.float() - float(ref_atom_num)
        probs = torch.exp(-0.5 * (delta / float(std)) ** 2)
        probs = probs / probs.sum()

    idx = torch.multinomial(probs, num_samples=batch_size, replacement=True)
    nodesxsample = candidates[idx]
    return nodesxsample


def load_sdf_molecule(sdf_path, mol_index=0, sanitize=False, remove_h=False):
    if not os.path.exists(sdf_path):
        raise FileNotFoundError(f"SDF file not found: {sdf_path}")

    supplier = Chem.SDMolSupplier(sdf_path, sanitize=sanitize, removeHs=False)
    mols = [mol for mol in supplier if mol is not None]

    if len(mols) == 0:
        raise ValueError(f"No valid molecule found in {sdf_path}")

    if mol_index < 0 or mol_index >= len(mols):
        raise IndexError(
            f"mol_index={mol_index} out of range, but only {len(mols)} molecules found in {sdf_path}"
        )

    mol = mols[mol_index]

    if remove_h:
        mol = Chem.RemoveHs(mol, sanitize=sanitize)

    if mol.GetNumConformers() == 0:
        raise ValueError(
            f"The selected molecule in {sdf_path} has no 3D conformer coordinates."
        )

    return mol


def build_skeleton_from_mol(mol, device, skeleton_mode="graph"):
    """
    skeleton_mode:
      - graph: 使用 utils.molecule_to_sklenton(mol) 提取 skeleton 节点坐标
      - atoms: 直接使用原分子全部原子坐标作为 skeleton
    """
    if skeleton_mode == "graph":
        G = utils.molecule_to_sklenton(mol)
        node_coords = np.array(
            [G.nodes[node]['coords'] for node in G.nodes if 'coords' in G.nodes[node]],
            dtype=np.float32
        )
        if len(node_coords) == 0:
            raise ValueError("utils.molecule_to_sklenton(mol) did not return valid skeleton coordinates.")
    elif skeleton_mode == "atoms":
        conformer = mol.GetConformer(0)
        coords_list = []
        for i in range(conformer.GetNumAtoms()):
            pos = conformer.GetAtomPosition(i)
            coords_list.append([pos.x, pos.y, pos.z])
        node_coords = np.array(coords_list, dtype=np.float32)
    else:
        raise ValueError(f"Unknown skeleton_mode: {skeleton_mode}")

    node_coords = node_coords - np.mean(node_coords, axis=0, keepdims=True)
    skeleton = torch.tensor(node_coords, device=device, dtype=torch.float32)
    return skeleton


def build_result_from_molecules(molecules):
    """
    直接从内存中的 molecules 构造结果，不再重新读 xyz 文件。
    保持和你原来 result 结构尽量一致。
    """
    pred_ligand_pos_traj = []
    pred_ligand_v_traj = []

    one_hot_all = molecules['one_hot']
    x_all = molecules['x']
    node_mask_all = molecules['node_mask']

    for i in range(one_hot_all.size(0)):
        one_hot = one_hot_all[i]          # [N, C]
        positions = x_all[i]              # [N, 3]
        node_mask = node_mask_all[i]      # [N, 1] or [N]

        if node_mask.dim() == 2:
            mask = node_mask.squeeze(-1).bool()
        else:
            mask = node_mask.bool()

        one_hot = one_hot[mask]
        positions = positions[mask]

        positions_centered = positions - positions.mean(dim=0, keepdim=True)
        atom_type = torch.argmax(one_hot, dim=1) + 1

        # 与你原脚本保持类似格式：重复 1000 次
        pred_ligand_pos_traj.append(
            positions_centered.unsqueeze(0).repeat(1000, 1, 1).double().numpy()
        )
        pred_ligand_v_traj.append(
            atom_type.unsqueeze(0).repeat(1000, 1).numpy()
        )

    result = {
        'pred_ligand_pos_traj': pred_ligand_pos_traj,
        'pred_ligand_v_traj': pred_ligand_v_traj,
    }
    return result


def analyze_and_save(
    args,
    eval_args,
    device,
    generative_model,
    nodes_dist,
    prop_dist,
    dataset_info,
    n_samples=10,
    batch_size=10,
    save_to_xyz=False,
    skeleton=None,
    ref_atom_num=None,
    node_num_window=None,
    node_num_std=1.0,
    sample_name="molecule"
):
    batch_size = min(batch_size, n_samples)
    assert n_samples % batch_size == 0

    molecules = {'one_hot': [], 'x': [], 'node_mask': []}
    start_time = time.time()

    save_dir = join(eval_args.model_path, 'eval/analyzed_molecules/', sample_name)
    if save_to_xyz:
        os.makedirs(save_dir, exist_ok=True)

    for i in range(int(n_samples / batch_size)):
        nodesxsample = sample_nodes_near_reference(
            ref_atom_num=ref_atom_num,
            batch_size=batch_size,
            device=device,
            window=node_num_window,
            std=node_num_std,
            min_nodes=1
        )
        # candidates = torch.tensor([23, 24, 25, 26, 27], device=device, dtype=torch.long)
        # probs = torch.tensor([0.1, 0.2, 0.4, 0.2, 0.1], device=device, dtype=torch.float32)
        # idx = torch.multinomial(probs, num_samples=batch_size, replacement=True)
        # nodesxsample = candidates[idx]
        print('nodesxsample:', nodesxsample.tolist())

        one_hot, charges, x, node_mask = sample(
            args,
            device,
            generative_model,
            dataset_info,
            prop_dist=prop_dist,
            nodesxsample=nodesxsample,
            skeleton=skeleton,
            mesh_data=None
        )

        molecules['one_hot'].append(one_hot.detach().cpu())
        molecules['x'].append(x.detach().cpu())
        molecules['node_mask'].append(node_mask.detach().cpu())

        current_num_samples = (i + 1) * batch_size
        secs_per_sample = (time.time() - start_time) / current_num_samples
        print('\t %d/%d Molecules generated at %.2f secs/sample' % (
            current_num_samples, n_samples, secs_per_sample))

        if save_to_xyz:
            id_from = i * batch_size
            qm9_visualizer.save_xyz_file(
                save_dir,
                one_hot,
                charges,
                x,
                dataset_info,
                id_from,
                name=sample_name,
                node_mask=node_mask
            )

    molecules = {key: torch.cat(molecules[key], dim=0) for key in molecules}
    stability_dict, rdkit_metrics = analyze_stability_for_molecules(
        molecules, dataset_info
    )

    return stability_dict, rdkit_metrics, molecules


def test(args, flow_dp, nodes_dist, device, dtype, loader, partition='Test', num_passes=1):
    flow_dp.eval()
    nll_epoch = 0
    n_samples = 0
    for pass_number in range(num_passes):
        with torch.no_grad():
            for i, data in enumerate(loader):
                x = data['positions'].to(device, dtype)
                node_mask = data['atom_mask'].to(device, dtype).unsqueeze(2)
                edge_mask = data['edge_mask'].to(device, dtype)
                one_hot = data['one_hot'].to(device, dtype)
                charges = (data['charges'] if args.include_charges else torch.zeros(0)).to(device, dtype)

                batch_size = x.size(0)

                x = remove_mean_with_mask(x, node_mask)
                check_mask_correct([x, one_hot], node_mask)
                assert_mean_zero_with_mask(x, node_mask)

                h = {'categorical': one_hot, 'integer': charges}

                if len(args.conditioning) > 0:
                    context = prepare_context(args.conditioning, data).to(device, dtype)
                    assert_correctly_masked(context, node_mask)
                else:
                    context = None

                nll, _, _ = losses.compute_loss_and_nll(
                    args, flow_dp, nodes_dist, x, h, node_mask, edge_mask, context
                )

                nll_epoch += nll.item() * batch_size
                n_samples += batch_size
                if i % args.n_report_steps == 0:
                    print(f"\r {partition} NLL \t, iter: {i}/{len(loader)}, "
                          f"NLL: {nll_epoch / n_samples:.2f}")

    return nll_epoch / n_samples

def save_molecules_as_sdf(molecules, dataset_info, out_dir, prefix='molecule', total_charge=0):
    os.makedirs(out_dir, exist_ok=True)

    atom_decoder = dataset_info['atom_decoder']
    num_mols = molecules['x'].size(0)

    for i in range(num_mols):
        x = molecules['x'][i]              # [N, 3]
        one_hot = molecules['one_hot'][i]  # [N, C]
        node_mask = molecules['node_mask'][i]

        if node_mask.dim() == 2:
            mask = node_mask.squeeze(-1).bool()
        else:
            mask = node_mask.bool()

        x = x[mask]
        one_hot = one_hot[mask]
        atom_idx = torch.argmax(one_hot, dim=1).cpu().tolist()

        mol_rw = Chem.RWMol()
        conf = Chem.Conformer(len(atom_idx))

        for j, idx in enumerate(atom_idx):
            symbol = atom_decoder[idx] if not isinstance(atom_decoder, dict) else atom_decoder[idx]
            atom = Chem.Atom(str(symbol))
            mol_rw.AddAtom(atom)

            pos = x[j].cpu().numpy()
            conf.SetAtomPosition(j, Point3D(float(pos[0]), float(pos[1]), float(pos[2])))

        mol = mol_rw.GetMol()
        mol.AddConformer(conf, assignId=True)

        try:
            # 关键改动：不要只做 connectivity，要直接做 bonds + bond orders
            rdDetermineBonds.DetermineBonds(
                mol,
                charge=total_charge,
                allowChargedFragments=True,
                embedChiral=True
            )

            Chem.SanitizeMol(mol)

        except Exception as e:
            print(f"[warning] molecule_{i:04d} bond assignment failed: {e}")
            # 失败的话你可以选择跳过，或者退回只保存原始坐标分子
            # 这里我建议跳过
            continue

        sdf_path = os.path.join(out_dir, f'{prefix}_{i:04d}.sdf')
        writer = Chem.SDWriter(sdf_path)
        writer.write(mol)
        writer.close()

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--model_path', type=str, default="outputs/edm_geom_drugs",
                        help='Specify model path')
    parser.add_argument('--sdf_path', type=str, required=True,
                        help='Input sdf file path')
    parser.add_argument('--mol_index', type=int, default=0,
                        help='Which molecule in the sdf file to use')
    parser.add_argument('--n_samples', type=int, default=100,
                        help='Number of molecules to generate')
    parser.add_argument('--batch_size_gen', type=int, default=100,
                        help='Generation batch size')
    parser.add_argument('--save_to_xyz', type=eval, default=True,
                        help='Whether to save generated molecules to xyz')
    parser.add_argument('--skeleton_mode', type=str, default='graph', choices=['graph', 'atoms'],
                        help='Use graph skeleton nodes or all atom coordinates as skeleton')
    parser.add_argument('--node_num_window', type=int, default=-1,
                        help='Sampling window around original atom count; -1 means auto')
    parser.add_argument('--node_num_std', type=float, default=1.0,
                        help='Gaussian std for discrete sampling around original atom count')
    parser.add_argument('--sanitize_sdf', type=eval, default=False,
                        help='Whether to sanitize sdf when reading')
    parser.add_argument('--seed', type=int, default=2026,
                        help='Random seed')

    eval_args, unparsed_args = parser.parse_known_args()

    random.seed(eval_args.seed)
    np.random.seed(eval_args.seed)
    torch.manual_seed(eval_args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(eval_args.seed)

    assert eval_args.model_path is not None

    with open(join(eval_args.model_path, 'args_220.pickle'), 'rb') as f:
        args = pickle.load(f)

    if not hasattr(args, 'normalization_factor'):
        args.normalization_factor = 1
    if not hasattr(args, 'aggregation_method'):
        args.aggregation_method = 'sum'

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if args.cuda else "cpu")
    args.device = device
    dtype = torch.float32
    utils.create_folders(args)

    dataloaders, charge_scale = dataset.retrieve_dataloaders(args)
    dataset_info = get_dataset_info(args.dataset, args.remove_h)

    # Load model
    generative_model, nodes_dist, prop_dist = get_model(
        args, device, dataset_info, dataloaders['train']
    )

    if prop_dist is not None:
        property_norms = compute_mean_mad(dataloaders, args.conditioning, args.dataset)
        prop_dist.set_normalizer(property_norms)

    generative_model.to(device)

    fn = 'generative_model_ema_220.npy' if args.ema_decay > 0 else 'generative_model_220.npy'
    flow_state_dict = torch.load(join(eval_args.model_path, fn), map_location=device)
    generative_model.load_state_dict(flow_state_dict, strict=False)

    # ===== 改动 1：直接从指定 SDF 读取分子 =====
    mol = load_sdf_molecule(
        sdf_path=eval_args.sdf_path,
        mol_index=eval_args.mol_index,
        sanitize=eval_args.sanitize_sdf,
        remove_h=args.remove_h
    )

    # 原始分子原子数，作为采样中心
    ref_atom_num = mol.GetNumAtoms()
    print(f"Reference molecule atom count: {ref_atom_num}")

    # ===== 改动 2：由输入分子构建 skeleton =====
    skeleton = build_skeleton_from_mol(
        mol=mol,
        device=device,
        skeleton_mode=eval_args.skeleton_mode
    )
    print(f"Skeleton shape: {tuple(skeleton.shape)}")

    sample_name = os.path.splitext(os.path.basename(eval_args.sdf_path))[0]
    sample_name = f"{sample_name}_mol{eval_args.mol_index}"

    # ===== 改动 3：不再依赖 atom_dists.pkl / mesh.pkl =====
    stability_dict, rdkit_metrics, molecules = analyze_and_save(
        args=args,
        eval_args=eval_args,
        device=device,
        generative_model=generative_model,
        nodes_dist=nodes_dist,
        prop_dist=prop_dist,
        dataset_info=dataset_info,
        n_samples=eval_args.n_samples,
        batch_size=eval_args.batch_size_gen,
        save_to_xyz=eval_args.save_to_xyz,
        skeleton=skeleton,
        ref_atom_num=ref_atom_num,
        node_num_window=eval_args.node_num_window,
        node_num_std=eval_args.node_num_std,
        sample_name=sample_name
    )

    print(stability_dict)

    if rdkit_metrics is not None:
        rdkit_metrics = rdkit_metrics[0]
        print("Validity %.4f, Uniqueness: %.4f, Novelty: %.4f" % (
            rdkit_metrics[0], rdkit_metrics[1], rdkit_metrics[2]
        ))
    else:
        print("Install rdkit toolkit to obtain Validity, Uniqueness, Novelty")

    # 直接从内存结果构造 .pt
    save_molecules_as_sdf(molecules,dataset_info,"./C41")


if __name__ == "__main__":
    main()