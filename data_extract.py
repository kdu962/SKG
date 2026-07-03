import os
import numpy as np
import torch
atomic_symbols = ['H', 'C', 'B', 'N', 'O', 'F', 'Si', 'P', 'S', 'Cl', 'Br', 'I', 'unknown']
atomic_numbers = [1, 6, 5, 7, 8, 9, 14, 15, 16, 17, 35, 53, 0]  # unknown 对应为 0
from collections import Counter

def expand_mol_index(mol_start_ptr, total_num_atoms=None):
    mol_start_ptr = np.asarray(mol_start_ptr)
    num_mols = len(mol_start_ptr)

    # 推断总原子数（若未提供）
    if total_num_atoms is None:
        total_num_atoms = mol_start_ptr[-1] if num_mols == 1 else mol_start_ptr[-1]
        total_num_atoms = total_num_atoms + 1  # 至少要有一个原子
    if num_mols > 1:
        total_num_atoms = max(total_num_atoms, mol_start_ptr[-1] + 1)

    # 若不提供原子总数，自动推断每个分子的范围
    atom_to_mol = np.zeros(total_num_atoms, dtype=np.int32)
    for i in range(num_mols):
        start = mol_start_ptr[i]
        end = mol_start_ptr[i + 1] if i + 1 < num_mols else total_num_atoms
        atom_to_mol[start:end] = i
    return atom_to_mol


def process_atom_types(atom_one_hot):
    # 原子序号映射
    atomic_numbers = np.array([1, 6, 5, 7, 8, 9, 14, 15, 16, 17, 35, 53, 0], dtype=np.int32)

    # 统计每种原子出现次数
    counts = atom_one_hot.astype(np.float64).sum(axis=0)

    # 统计原子数目（以列表返回，附上原子类型）
    atom_count_dict = {symbol: int(count) for symbol, count in zip(
        ['H', 'C', 'B', 'N', 'O', 'F', 'Si', 'P', 'S', 'Cl', 'Br', 'I', 'unknown'],
        counts
    )}

    # 将 one-hot 转为原子序号数组，形状为 [num_atoms]
    atom_type_index = np.argmax(atom_one_hot, axis=1)
    atom_Z_array = atomic_numbers[atom_type_index]  # 原子序号数组

    return atom_count_dict, atom_Z_array


def count_atom_stats(mol_start_ptr, total_num_atoms=None):
    mol_start_ptr = np.asarray(mol_start_ptr)
    num_mols = len(mol_start_ptr)

    # 推断原子总数（可选）
    if total_num_atoms is None:
        total_num_atoms = mol_start_ptr[-1]
    atom_counts_per_mol = []

    for i in range(num_mols):
        start = mol_start_ptr[i]
        end = mol_start_ptr[i+1] if i+1 < num_mols else total_num_atoms
        atom_count = end - start
        atom_counts_per_mol.append(atom_count)

    # 最大原子数
    max_atoms = max(atom_counts_per_mol)

    # 每种原子数出现的频率统计（分子个数）
    atom_count_distribution = Counter(atom_counts_per_mol)

    return max_atoms, atom_count_distribution


drugs_xyz = np.load("data/moses/data/data/MOSES2/MOSES2_training_val_xyz_array.npy")
drugs_features = np.load("data/moses/data/data/MOSES2/MOSES2_training_val_node_features_array.npy")
drugs_pointer = np.load("data/moses/data/data/MOSES2/MOSES2_training_val_atoms_pointer.npy")

#drugs_features = drugs_features[:,:14]

drugs_mask = expand_mol_index(drugs_pointer)
drugs_mask = drugs_mask[:-1]

atom_count, atom_types = process_atom_types(drugs_features)
drugs_mask = np.asarray(drugs_mask).reshape(-1, 1)  # [n_nodes, 1]
atom_types = np.asarray(atom_types).reshape(-1, 1)  # [n_nodes, 1]
data = np.concatenate([drugs_mask, atom_types ,drugs_xyz], axis=1)

np.save("data/moses/MOSES2_edm_data.npy", data)