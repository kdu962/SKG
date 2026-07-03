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
from equivariant_diffusion.utils import assert_mean_zero_with_mask, remove_mean_with_mask,\
    assert_correctly_masked
import torch
import time
import pickle
from configs.datasets_config import get_dataset_info
from os.path import join
from qm9.sampling import sample
from qm9.analyze import analyze_stability_for_molecules, analyze_node_distribution
from qm9.utils import prepare_context, compute_mean_mad
from qm9 import visualizer as qm9_visualizer
import qm9.losses as losses
import numpy as np
from configs.datasets_config import qm9_with_h, geom_with_h, moses_no_h
import glob
import random

try:
    from qm9 import rdkit_functions
except ModuleNotFoundError:
    print('Not importing rdkit functions.')


def check_mask_correct(variables, node_mask):
    for variable in variables:
        assert_correctly_masked(variable, node_mask)


def analyze_and_save(args, eval_args, device, generative_model,
                     nodes_dist, prop_dist, dataset_info, n_samples=10,
                     batch_size=10, save_to_xyz=False, skeleton=None, atom_dist=None,
                     atom_nums=None, mesh_data=None, guidance_method='chamfer'):
    batch_size = min(batch_size, n_samples)
    assert n_samples % batch_size == 0
    molecules = {'one_hot': [], 'x': [], 'node_mask': []}
    start_time = time.time()
    for i in range(int(n_samples/batch_size)):
        # nodesxsample = nodes_dist.sample(batch_size)
        #nodesxsample = torch.full((batch_size,), 24)
        atom_num_keys = list(atom_nums.keys())
        nodesxsample = torch.tensor(np.random.choice(atom_num_keys, batch_size, p=atom_dist), device=device ,dtype=torch.long)
        print('nodesxsample:', nodesxsample)
        one_hot, charges, x, node_mask = sample(
            args, device, generative_model, dataset_info, prop_dist=prop_dist,
            nodesxsample=nodesxsample, skeleton=skeleton, mesh_data=mesh_data,
            guidance_method=guidance_method)

        molecules['one_hot'].append(one_hot.detach().cpu())
        molecules['x'].append(x.detach().cpu())
        molecules['node_mask'].append(node_mask.detach().cpu())

        current_num_samples = (i+1) * batch_size
        secs_per_sample = (time.time() - start_time) / current_num_samples
        print('\t %d/%d Molecules generated at %.2f secs/sample' % (
            current_num_samples, n_samples, secs_per_sample))

        if save_to_xyz:
            id_from = i * batch_size
            qm9_visualizer.save_xyz_file(
                join(eval_args.model_path, 'eval/analyzed_molecules/'),
                one_hot, charges, x, dataset_info, id_from, name='molecule',
                node_mask=node_mask)

    molecules = {key: torch.cat(molecules[key], dim=0) for key in molecules}
    stability_dict, rdkit_metrics = analyze_stability_for_molecules(
        molecules, dataset_info)

    return stability_dict, rdkit_metrics


def test(args, flow_dp, nodes_dist, device, dtype, loader, partition='Test', num_passes=1):
    flow_dp.eval()
    nll_epoch = 0
    n_samples = 0
    for pass_number in range(num_passes):
        with torch.no_grad():
            for i, data in enumerate(loader):
                # Get data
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

                # transform batch through flow
                nll, _, _ = losses.compute_loss_and_nll(args, flow_dp, nodes_dist, x, h, node_mask,
                                                        edge_mask, context)
                # standard nll from forward KL

                nll_epoch += nll.item() * batch_size
                n_samples += batch_size
                if i % args.n_report_steps == 0:
                    print(f"\r {partition} NLL \t, iter: {i}/{len(loader)}, "
                          f"NLL: {nll_epoch/n_samples:.2f}")

    return nll_epoch/n_samples

def load_xyz_files(path, shuffle=True):
    files = glob.glob(path + "/*.txt")
    if shuffle:
        random.shuffle(files)
    return files

def load_molecule_xyz(file, dataset_info):
    with open(file, encoding='utf8') as f:
        n_atoms = int(f.readline())
        one_hot = torch.zeros(n_atoms, len(dataset_info['atom_decoder']))
        charges = torch.zeros(n_atoms, 1)
        positions = torch.zeros(n_atoms, 3)
        f.readline()
        atoms = f.readlines()
        for i in range(n_atoms):
            atom = atoms[i].split(' ')
            atom_type = atom[0]
            one_hot[i, dataset_info['atom_encoder'][atom_type]] = 1
            position = torch.Tensor([float(e) for e in atom[1:]])
            positions[i, :] = position
        return positions, one_hot, charges



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default="outputs/edm_geom_drugs",
                        help='Specify model path')
    parser.add_argument('--n_samples', type=int, default=100,
                        help='Specify model path')
    parser.add_argument('--batch_size_gen', type=int, default=100,
                        help='Specify model path')
    parser.add_argument('--save_to_xyz', type=eval, default=True,
                        help='Should save samples to xyz files.')
    parser.add_argument('--guidance_method', type=str, default='chamfer',
                        choices=['none', 'chamfer', 'overlap', 'uniguide'],
                        help='Sampling guidance: chamfer=guidence_with_skeleton, '
                             'overlap=guidence_with_skeleton_tanimoto, '
                             'uniguide=guidence_with_mesh, none=no guidance.')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directory for per-data_id .pt results. Defaults to '
                             './eval_analyze_<guidance_method>.')

    eval_args, unparsed_args = parser.parse_known_args()

    assert eval_args.model_path is not None

    with open(join(eval_args.model_path, 'args_220.pickle'), 'rb') as f:
        args = pickle.load(f)

    # CAREFUL with this -->
    if not hasattr(args, 'normalization_factor'):
        args.normalization_factor = 1
    if not hasattr(args, 'aggregation_method'):
        args.aggregation_method = 'sum'

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if args.cuda else "cpu")
    args.device = device
    dtype = torch.float32
    utils.create_folders(args)

    # Retrieve QM9 dataloaders
    dataloaders, charge_scale = dataset.retrieve_dataloaders(args)

    dataset_info = get_dataset_info(args.dataset, args.remove_h)

    ligand_index_dict_file = open("./data/moses/index_map.txt", 'r')

    ligand_index_dict = {}

    for line in ligand_index_dict_file.readlines():
        items = line.strip().split(":")
        ligand_index_dict[int(items[0])] = int(items[1])

    ligand_index_dict_file.close()


    # with open('/mnt/e/projects/MolTree/crossdocked_pocket10/index.pkl', 'rb') as f:
    #    index = pickle.load(f)
    #
    # print(index[0][1])
    #mol = Chem.MolFromMolFile('/mnt/e/projects/MolTree/crossdocked_pocket10/%s' % index[0][1], sanitize=False)
    #mol = Chem.MolFromMolFile('/mnt/e/projects/MolTree/crossdocked_pocket10/AACL1_BRADU_2_326_0/3pzc_B_rec_4h2w_5gp_lig_tt_min_0.sdf', sanitize=False)
    #mol = Chem.MolFromMolFile('./ZY616.sdf', sanitize=False)
    test_data = pickle.load(open('data/moses/MOSES2_test_mol.pkl', 'rb'))

    # Load model
    generative_model, nodes_dist, prop_dist = get_model(args, device, dataset_info, dataloaders['train'])
    if prop_dist is not None:
        property_norms = compute_mean_mad(dataloaders, args.conditioning, args.dataset)
        prop_dist.set_normalizer(property_norms)
    generative_model.to(device)

    fn = 'generative_model_ema_220.npy' if args.ema_decay > 0 else 'generative_model_220.npy'
    flow_state_dict = torch.load(join(eval_args.model_path, fn), map_location=device)
    generative_model.load_state_dict(flow_state_dict, strict=False)

    with open('atom_dists.pkl', 'rb') as f:
        atom_nums, atom_dist = pickle.load(f)

    with open('mesh.pkl', 'rb') as f:
        mesh_data = pickle.load(f)

    output_dir = eval_args.output_dir or f'./eval_analyze_{eval_args.guidance_method}'
    os.makedirs(output_dir, exist_ok=True)

    for data_id in range(0,  1000):
        print(f"Running data_id={data_id}")
        idx = ligand_index_dict[data_id]
        mol = test_data[idx]
        skeleton = None

        G = utils.molecule_to_sklenton(mol)
        node_coords = np.array([G.nodes[node]['coords'] for node in G.nodes if 'coords' in G.nodes[node]])
        node_coords -= np.mean(node_coords, axis=0)
        skeleton = torch.tensor(node_coords, device=device,dtype=torch.float32)
        print(skeleton)

        # conformer = mol.GetConformer(0)
        # coords_list = []
        # for i in range(conformer.GetNumAtoms()):
        #     pos = conformer.GetAtomPosition(i)
        #     coords_list.append([pos.x, pos.y, pos.z])
        # skeleton = torch.tensor(coords_list, device=device, dtype=torch.float32)



        # Analyze stability, validity, uniqueness and novelty
        stability_dict, rdkit_metrics = analyze_and_save(
            args, eval_args, device, generative_model, nodes_dist,
            prop_dist, dataset_info, n_samples=eval_args.n_samples,
            batch_size=eval_args.batch_size_gen, save_to_xyz=eval_args.save_to_xyz,
            skeleton=skeleton, atom_dist=atom_dist[data_id],
            atom_nums=atom_nums[data_id], mesh_data=mesh_data[data_id],
            guidance_method=eval_args.guidance_method)
        print(stability_dict)

        if rdkit_metrics is not None:
            rdkit_metrics = rdkit_metrics[0]
            print("Validity %.4f, Uniqueness: %.4f, Novelty: %.4f" % (rdkit_metrics[0], rdkit_metrics[1], rdkit_metrics[2]))
        else:
            print("Install rdkit roolkit to obtain Validity, Uniqueness, Novelty")

        files = load_xyz_files('./outputs/edm_geom_drugs/eval/analyzed_molecules')
        pred_ligand_pos = []
        pred_ligand_v = []
        for file in files:
            x, one_hot, _ = load_molecule_xyz(file, dataset_info=moses_no_h)
            positions = x.view(-1, 3)  
            positions_centered = positions - positions.mean(dim=0, keepdim=True)
            one_hot = one_hot.view(-1, 7).type(torch.float32)
            atom_type = torch.argmax(one_hot, dim=1)
            atom_type += 1
            positions_centered = positions_centered.type(torch.float64).numpy()
            atom_type = atom_type.numpy()
            pred_ligand_v.append(atom_type)
            pred_ligand_pos.append(positions_centered)
        result = {
            'pred_ligand_pos': pred_ligand_pos,
            'pred_ligand_v': pred_ligand_v,
        }
        torch.save(result, join(output_dir, f'result_{data_id}.pt'))

    # In GEOM-Drugs the validation partition is named 'val', not 'valid'.
    if args.dataset == 'geom':
        val_name = 'val'
        num_passes = 1
    else:
        val_name = 'valid'
        num_passes = 5

    # Evaluate negative log-likelihood for the validation and test partitions
    '''val_nll = test(args, generative_model, nodes_dist, device, dtype,
                   dataloaders[val_name],
                   partition='Val')
    print(f'Final val nll {val_nll}')
    test_nll = test(args, generative_model, nodes_dist, device, dtype,
                    dataloaders['test'],
                    partition='Test', num_passes=num_passes)
    print(f'Final test nll {test_nll}')

    print(f'Overview: val nll {val_nll} test nll {test_nll}', stability_dict)
    with open(join(eval_args.model_path, 'eval_log.txt'), 'w') as f:
        print(f'Overview: val nll {val_nll} test nll {test_nll}',
              stability_dict,
              file=f)'''


if __name__ == "__main__":
    main()
