import numpy as np
import getpass
import os
import torch
from rdkit import Chem
import networkx as nx

# Folders
def create_folders(args):
    try:
        os.makedirs('outputs')
    except OSError:
        pass

    try:
        os.makedirs('outputs/' + args.exp_name)
    except OSError:
        pass


# Model checkpoints
def save_model(model, path):
    torch.save(model.state_dict(), path)

def load_model(model, path):
    model.load_state_dict(torch.load(path))
    model.eval()
    return model


#Gradient clipping
class Queue():
    def __init__(self, max_len=50):
        self.items = []
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def add(self, item):
        self.items.insert(0, item)
        if len(self) > self.max_len:
            self.items.pop()

    def mean(self):
        return np.mean(self.items)

    def std(self):
        return np.std(self.items)


def gradient_clipping(flow, gradnorm_queue):
    # Allow gradient norm to be 150% + 2 * stdev of the recent history.
    max_grad_norm = 1.5 * gradnorm_queue.mean() + 2 * gradnorm_queue.std()

    # Clips gradient and returns the norm
    grad_norm = torch.nn.utils.clip_grad_norm_(
        flow.parameters(), max_norm=max_grad_norm, norm_type=2.0)

    if float(grad_norm) > max_grad_norm:
        gradnorm_queue.add(float(max_grad_norm))
    else:
        gradnorm_queue.add(float(grad_norm))

    if float(grad_norm) > max_grad_norm:
        print(f'Clipped gradient with value {grad_norm:.1f} '
              f'while allowed {max_grad_norm:.1f}')
    return grad_norm


# Rotation data augmntation
def random_rotation(x):
    bs, n_nodes, n_dims = x.size()
    device = x.device
    angle_range = np.pi * 2
    if n_dims == 2:
        theta = torch.rand(bs, 1, 1).to(device) * angle_range - np.pi
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)
        R_row0 = torch.cat([cos_theta, -sin_theta], dim=2)
        R_row1 = torch.cat([sin_theta, cos_theta], dim=2)
        R = torch.cat([R_row0, R_row1], dim=1)

        x = x.transpose(1, 2)
        x = torch.matmul(R, x)
        x = x.transpose(1, 2)

    elif n_dims == 3:

        # Build Rx
        Rx = torch.eye(3).unsqueeze(0).repeat(bs, 1, 1).to(device)
        theta = torch.rand(bs, 1, 1).to(device) * angle_range - np.pi
        cos = torch.cos(theta)
        sin = torch.sin(theta)
        Rx[:, 1:2, 1:2] = cos
        Rx[:, 1:2, 2:3] = sin
        Rx[:, 2:3, 1:2] = - sin
        Rx[:, 2:3, 2:3] = cos

        # Build Ry
        Ry = torch.eye(3).unsqueeze(0).repeat(bs, 1, 1).to(device)
        theta = torch.rand(bs, 1, 1).to(device) * angle_range - np.pi
        cos = torch.cos(theta)
        sin = torch.sin(theta)
        Ry[:, 0:1, 0:1] = cos
        Ry[:, 0:1, 2:3] = -sin
        Ry[:, 2:3, 0:1] = sin
        Ry[:, 2:3, 2:3] = cos

        # Build Rz
        Rz = torch.eye(3).unsqueeze(0).repeat(bs, 1, 1).to(device)
        theta = torch.rand(bs, 1, 1).to(device) * angle_range - np.pi
        cos = torch.cos(theta)
        sin = torch.sin(theta)
        Rz[:, 0:1, 0:1] = cos
        Rz[:, 0:1, 1:2] = sin
        Rz[:, 1:2, 0:1] = -sin
        Rz[:, 1:2, 1:2] = cos

        x = x.transpose(1, 2)
        x = torch.matmul(Rx, x)
        #x = torch.matmul(Rx.transpose(1, 2), x)
        x = torch.matmul(Ry, x)
        #x = torch.matmul(Ry.transpose(1, 2), x)
        x = torch.matmul(Rz, x)
        #x = torch.matmul(Rz.transpose(1, 2), x)
        x = x.transpose(1, 2)
    else:
        raise Exception("Not implemented Error")

    return x.contiguous()


# Other utilities
def get_wandb_username(username):
    if username == 'cvignac':
        return 'cvignac'
    current_user = getpass.getuser()
    if current_user == 'victor' or current_user == 'garciasa':
        return 'vgsatorras'
    else:
        return username


def contract_degree_2_nodes(G):
    G = G.copy()  # 不修改原图
    processed_nodes = set()

    # 遍历图中的所有节点
    for node in list(G.nodes):
        # 如果节点已被处理或不是度为2，则跳过
        if node in processed_nodes or G.degree(node) != 2 or G.nodes[node]['is_ring']:
            continue

        neighbors = list(G.neighbors(node))
        if len(neighbors) != 2:
            continue  # 安全起见，再判断一次

        u, v = neighbors
        # 添加边 u-v（如果不存在）
        if not G.has_edge(u, v):
            G.add_edge(u, v)

        # 删除中间节点
        G.remove_node(node)

        # 标记 u 和 v 为已处理，防止之后再被当作度为2节点处理
        processed_nodes.update([u, v])

    return G

def euclidean_distance(coord1, coord2):
    return np.linalg.norm(np.array(coord1) - np.array(coord2))


def remove_short_leaf_nodes(G, threshold=2.0):
    G = G.copy()  # 不修改原图
    to_remove = []

    for node in G.nodes:
        if G.degree(node) == 1:
            neighbor = next(G.neighbors(node))
            coord1 = G.nodes[node].get("coords")
            coord2 = G.nodes[neighbor].get("coords")

            if coord1 is None or coord2 is None:
                continue  # 如果缺坐标则跳过

            dist = euclidean_distance(coord1, coord2)
            if dist < threshold:
                to_remove.append(node)

    G.remove_nodes_from(to_remove)
    return G

def molecule_to_sklenton(mol):

    # 获取分子的 Conformer 来提取坐标信息
    conformer = mol.GetConformer()
    sssr = Chem.GetSymmSSSR(mol)


    ring_info = mol.GetRingInfo()
    atom_rings = list(ring_info.AtomRings())
    G = nx.Graph()

    ring_nodes = {}

    for i, ring in enumerate(atom_rings):
        ring_id = ring[0]
        ring_nodes[ring_id] = ring
        ring_coords = np.mean([np.array(conformer.GetAtomPosition(atom_idx)) for atom_idx in ring], axis=0)
        G.add_node(ring_id, coords=ring_coords, is_ring = True)
    for atom in mol.GetAtoms():
        atom_idx = atom.GetIdx()
        in_ring = any(atom_idx in ring for ring in atom_rings)
        if not in_ring:
            atom_coords = np.array(conformer.GetAtomPosition(atom_idx))
            G.add_node(atom_idx, coords=atom_coords, is_ring = False)
    for bond in mol.GetBonds():
        start_atom = bond.GetBeginAtomIdx()
        end_atom = bond.GetEndAtomIdx()

        start_in_ring = [ring_id for ring_id, ring in ring_nodes.items() if start_atom in ring]
        end_in_ring = [ring_id for ring_id, ring in ring_nodes.items() if end_atom in ring]

        if start_in_ring and end_in_ring:
            if start_in_ring[0] != end_in_ring[0]:
                G.add_edge(start_in_ring[0], end_in_ring[0])
        elif start_in_ring:
            G.add_edge(start_in_ring[0], end_atom)
        elif end_in_ring:
            G.add_edge(end_in_ring[0], start_atom)
        else:
            G.add_edge(start_atom, end_atom)
    ring_ids = list(ring_nodes.keys())
    for i in range(len(ring_ids)):
        for j in range(i + 1, len(ring_ids)):
            ring_i_atoms = set(ring_nodes[ring_ids[i]])
            ring_j_atoms = set(ring_nodes[ring_ids[j]])

            if ring_i_atoms.intersection(ring_j_atoms):
                G.add_edge(ring_ids[i], ring_ids[j])

    for i in range(1):
        G = contract_degree_2_nodes(G)
        G = remove_short_leaf_nodes(G)

    return G

    # mols = Chem.RWMol()
    # atom_indices = {}
    # graph_indices = {}
    # for i, node in enumerate(G.nodes):
    #     mols.AddAtom(Chem.Atom('C'))
    #     atom_indices[i] = node
    #     graph_indices[node] = i
    # for edge in G.edges:
    #     mols.AddBond(graph_indices[edge[0]], graph_indices[edge[1]], Chem.BondType.SINGLE)
    # skelenton = mols.GetMol()
    # conf = Chem.Conformer(skelenton.GetNumAtoms())
    # for node, data in G.nodes(data=True):
    #     x, y, z = data['coords']
    #     conf.SetAtomPosition(graph_indices[node], Chem.rdGeometry.Point3D(x, y, z))
    # skelenton.AddConformer(conf, assignId=True)
    # return skelenton

if __name__ == "__main__":


    ## Test random_rotation
    bs = 2
    n_nodes = 16
    n_dims = 3
    x = torch.randn(bs, n_nodes, n_dims)
    print(x)
    x = random_rotation(x)
    #print(x)
