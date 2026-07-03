import torch
import numpy as np
import torch.nn.functional as F
from rdkit.Chem.MolDb.FingerprintUtils import similarityMethods
from torch_scatter import scatter_mean
from sklearn.neighbors import KDTree

class EMA():
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new


def sum_except_batch(x):
    return x.reshape(x.size(0), -1).sum(dim=-1)


def remove_mean(x):
    mean = torch.mean(x, dim=1, keepdim=True)
    x = x - mean
    return x


def remove_mean_with_mask(x, node_mask):
    masked_max_abs_value = (x * (1 - node_mask)).abs().sum().item()
    assert masked_max_abs_value < 1e-5, f'Error {masked_max_abs_value} too high'
    N = node_mask.sum(1, keepdims=True)

    mean = torch.sum(x, dim=1, keepdim=True) / N
    x = x - mean * node_mask
    return x


def assert_mean_zero(x):
    mean = torch.mean(x, dim=1, keepdim=True)
    assert mean.abs().max().item() < 1e-4


def assert_mean_zero_with_mask(x, node_mask, eps=1e-10):
    assert_correctly_masked(x, node_mask)
    largest_value = x.abs().max().item()
    error = torch.sum(x, dim=1, keepdim=True).abs().max().item()
    rel_error = error / (largest_value + eps)
    assert rel_error < 1e-2, f'Mean is not zero, relative_error {rel_error}'


def assert_correctly_masked(variable, node_mask):
    assert (variable * (1 - node_mask)).abs().max().item() < 1e-4, \
        'Variables not masked properly.'


def center_gravity_zero_gaussian_log_likelihood(x):
    assert len(x.size()) == 3
    B, N, D = x.size()
    assert_mean_zero(x)

    # r is invariant to a basis change in the relevant hyperplane.
    r2 = sum_except_batch(x.pow(2))

    # The relevant hyperplane is (N-1) * D dimensional.
    degrees_of_freedom = (N-1) * D

    # Normalizing constant and logpx are computed:
    log_normalizing_constant = -0.5 * degrees_of_freedom * np.log(2*np.pi)
    log_px = -0.5 * r2 + log_normalizing_constant

    return log_px


def sample_center_gravity_zero_gaussian(size, device):
    assert len(size) == 3
    x = torch.randn(size, device=device)

    # This projection only works because Gaussian is rotation invariant around
    # zero and samples are independent!
    x_projected = remove_mean(x)
    return x_projected


def center_gravity_zero_gaussian_log_likelihood_with_mask(x, node_mask):
    assert len(x.size()) == 3
    B, N_embedded, D = x.size()
    assert_mean_zero_with_mask(x, node_mask)

    # r is invariant to a basis change in the relevant hyperplane, the masked
    # out values will have zero contribution.
    r2 = sum_except_batch(x.pow(2))

    # The relevant hyperplane is (N-1) * D dimensional.
    N = node_mask.squeeze(2).sum(1)  # N has shape [B]
    degrees_of_freedom = (N-1) * D

    # Normalizing constant and logpx are computed:
    log_normalizing_constant = -0.5 * degrees_of_freedom * np.log(2*np.pi)
    log_px = -0.5 * r2 + log_normalizing_constant

    return log_px


def sample_center_gravity_zero_gaussian_with_mask(size, device, node_mask):
    assert len(size) == 3
    x = torch.randn(size, device=device)

    x_masked = x * node_mask

    # This projection only works because Gaussian is rotation invariant around
    # zero and samples are independent!
    x_projected = remove_mean_with_mask(x_masked, node_mask)
    return x_projected


def standard_gaussian_log_likelihood(x):
    # Normalizing constant and logpx are computed:
    log_px = sum_except_batch(-0.5 * x * x - 0.5 * np.log(2*np.pi))
    return log_px


def sample_gaussian(size, device):
    x = torch.randn(size, device=device)
    return x


def standard_gaussian_log_likelihood_with_mask(x, node_mask):
    # Normalizing constant and logpx are computed:
    log_px_elementwise = -0.5 * x * x - 0.5 * np.log(2*np.pi)
    log_px = sum_except_batch(log_px_elementwise * node_mask)
    return log_px


def sample_gaussian_with_mask(size, device, node_mask):
    x = torch.randn(size, device=device)
    x_masked = x * node_mask
    return x_masked

def soft_chamfer_batched(A, B, temperature=0.01, eps=1e-8, mask_A=None, mask_B=None):
    """
    Soft Chamfer 距离（可微），适用于批量张量：
    - A: [B, N, 3]
    - B: [B, M, 3] 或 [M, 3]（若为 [M, 3] 将自动 broadcast 到 batch）

    返回标量（对 batch 取均值）。
    """
    assert A.dim() == 3, "A 必须是 [B,N,3]"
    if B.dim() == 2:
        B = B.unsqueeze(0).expand(A.size(0), -1, -1)
    
    safe_temp = max(float(temperature), eps)
    dist = torch.cdist(A, B)  # [B, N, M]
    
    # A -> B 方向
    logits = -dist / safe_temp
    if mask_B is not None:
        mB = mask_B.squeeze(-1) if mask_B.dim() == 3 else mask_B  # [B,M]
        logits = logits.masked_fill(~mB.unsqueeze(1).bool(), float('-inf'))
    weights_A = F.softmax(logits, dim=2)  # [B, N, M]
    soft_min_A_to_B_per_point = (weights_A * dist).sum(dim=2)  # [B, N]
    
    if mask_A is not None:
        mA = mask_A.squeeze(-1) if mask_A.dim() == 3 else mask_A  # [B,N]
        denom_A = mA.sum(dim=1).clamp_min(1.0)  # [B]
        soft_min_A_to_B = (soft_min_A_to_B_per_point * mA).sum(dim=1) / denom_A  # [B]
    else:
        soft_min_A_to_B = soft_min_A_to_B_per_point.mean(dim=1)  # [B]

    # B -> A 方向
    logits_T = -dist / safe_temp
    if mask_A is not None:
        mA = mask_A.squeeze(-1) if mask_A.dim() == 3 else mask_A  # [B,N]
        logits_T = logits_T.masked_fill(~mA.unsqueeze(2).bool(), float('-inf'))
    weights_B = F.softmax(logits_T, dim=1)  # [B, N, M]
    soft_min_B_to_A_per_point = (weights_B * dist).sum(dim=1)  # [B, M]
    
    if mask_B is not None:
        mB = mask_B.squeeze(-1) if mask_B.dim() == 3 else mask_B  # [B,M]
        denom_B = mB.sum(dim=1).clamp_min(1.0)  # [B]
        soft_min_B_to_A = (soft_min_B_to_A_per_point * mB).sum(dim=1) / denom_B  # [B]
    else:
        soft_min_B_to_A = soft_min_B_to_A_per_point.mean(dim=1)  # [B]
    
    return (soft_min_A_to_B + soft_min_B_to_A).mean()


def soft_chamfer_indexed(A, B, batch_A, batch_B, temperature=0.01, eps=1e-8):
    """
    Soft Chamfer 距离（可微），适用于带 batch 索引的点云：
    - A: [N, 3], batch_A: [N] 标识每个点属于哪个点云
    - B: [M, 3], batch_B: [M] 标识每个点属于哪个点云
    
    返回标量（对所有点云取均值）。
    """
    assert A.dim() == 2 and B.dim() == 2, "A 和 B 必须是 [N,3] 和 [M,3]"
    assert batch_A.dim() == 1 and batch_B.dim() == 1, "batch 索引必须是 [N] 和 [M]"
    
    # 获取唯一的 batch 索引
    unique_batches_A = torch.unique(batch_A)
    unique_batches_B = torch.unique(batch_B)
    all_batches = torch.unique(torch.cat([unique_batches_A, unique_batches_B]))
    
    total_similarity = 0.0
    batch_count = 0
    
    for batch_idx in all_batches:
        # 提取当前 batch 的点
        mask_A_batch = (batch_A == batch_idx)
        mask_B_batch = (batch_B == batch_idx)
        
        if not mask_A_batch.any() or not mask_B_batch.any():
            continue
            
        A_batch = A[mask_A_batch]  # [N_batch, 3]
        B_batch = B[mask_B_batch]  # [M_batch, 3]
        
        # 计算当前 batch 的 soft chamfer
        dist = torch.cdist(A_batch, B_batch)  # [N_batch, M_batch]
        safe_temp = max(float(temperature), eps)
        
        # A -> B
        logits = -dist / safe_temp
        weights_A = F.softmax(logits, dim=1)  # [N_batch, M_batch]
        soft_min_A_to_B = (weights_A * dist).sum(dim=1).mean()
        
        # B -> A
        logits_T = -dist / safe_temp
        weights_B = F.softmax(logits_T, dim=0)  # [N_batch, M_batch]
        soft_min_B_to_A = (weights_B * dist).sum(dim=0).mean()
        
        total_similarity += soft_min_A_to_B + soft_min_B_to_A
        batch_count += 1
    
    return total_similarity / max(batch_count, 1)


def soft_chamfer(A, B, temperature=0.01, eps=1e-8, mask_A=None, mask_B=None, batch_A=None, batch_B=None):
    """
    Soft Chamfer 距离的统一接口：
    - 如果 A 是 [B,N,3]，调用 soft_chamfer_batched
    - 如果 A 是 [N,3] 且提供了 batch 索引，调用 soft_chamfer_indexed
    - 否则调用 soft_chamfer_batched（将 A 视为单 batch）
    """
    if A.dim() == 3:
        return soft_chamfer_batched(A, B, temperature, eps, mask_A, mask_B)
    elif A.dim() == 2 and batch_A is not None:
        return soft_chamfer_indexed(A, B, batch_A, batch_B, temperature, eps)
    else:
        # 将 [N,3] 视为单 batch 的 [1,N,3]
        A_batched = A.unsqueeze(0)
        if B.dim() == 2:
            B_batched = B.unsqueeze(0)
        else:
            B_batched = B
        return soft_chamfer_batched(A_batched, B_batched, temperature, eps, mask_A, mask_B)


def guidence_with_skeleton(z, skeleton, node_mask, n_samples, n_nodes, gamma, step_scale=10.0):
    """
    使用 skeleton 对 z 的前三维坐标进行引导更新。
    - 去除硬编码步长，增加 step_scale；
    - 去除打印；
    - 掩码与中心化向量化；
    - 保持梯度仅对坐标生效，并在其余维度补零。
    """
    z_d = z.shape[2]
    with torch.enable_grad():
        x = z[:, :, :3].detach().requires_grad_(True)
        expanded_skeleton = skeleton.unsqueeze(0).expand(n_samples, -1, -1)
        similarity = soft_chamfer_batched(x, expanded_skeleton, mask_A=node_mask)
        print("Similarity:", similarity.mean().item())
        grad = torch.autograd.grad(similarity, x, create_graph=False, retain_graph=False)[0]

    grad = grad * node_mask  # [B,N,3]
    mean_vec = (grad * node_mask).sum(dim=1, keepdim=True)
    denom = node_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_vec = mean_vec / denom
    grad = grad - mean_vec  # 中心化，仅前三维

    if z_d > 3:
        zeros_pad = torch.zeros((n_samples, n_nodes, z_d - 3), device=grad.device, dtype=grad.dtype)
        grad = torch.cat([grad, zeros_pad], dim=2)
    grad = grad * node_mask

    gamma = gamma.unsqueeze(2)
    step = step_scale * torch.sqrt(torch.sigmoid(gamma))
    z = z - step * grad

    return z

def guidence_with_skeleton_indexed(z, skeleton, batch_indices, gamma, step_scale=20.0):
    """
    使用 skeleton 对 z 的前三维坐标进行引导更新，适用于 soft_chamfer_indexed。
    
    参数:
    - z: [B*N, D] 张量，包含所有样本的节点特征
    - skeleton: [M, 3] 张量，骨架点坐标
    - batch_indices: [B*N] 张量，标识每个节点属于哪个样本
    - gamma: [B] 张量，引导强度参数
    - step_scale: 步长缩放因子
    
    返回:
    - z: 更新后的 [B*N, D] 张量
    """
    z_d = z.shape[1]
    n_samples = batch_indices.max().item() + 1
    
    with torch.enable_grad():
        x = z[:, :3].detach().requires_grad_(True)  # [B*N, 3]
        
        # 为 skeleton 创建对应的 batch 索引
        # 假设每个样本使用相同的 skeleton
        skeleton_batch_indices = torch.arange(n_samples, device=skeleton.device)
        skeleton_batch_indices = skeleton_batch_indices.repeat_interleave(skeleton.size(0))
        
        # 计算相似度
        similarity = soft_chamfer_indexed(x, skeleton, batch_indices, skeleton_batch_indices)
        
        # 计算梯度
        grad = torch.autograd.grad(similarity, x, create_graph=False, retain_graph=False)[0]  # [B*N, 3]
    
    # 对每个样本分别进行中心化
    for i in range(n_samples):
        sample_mask = (batch_indices == i)
        if sample_mask.any():
            sample_grad = grad[sample_mask]  # [N_i, 3]
            mean_vec = sample_grad.mean(dim=0, keepdim=True)  # [1, 3]
            grad[sample_mask] = sample_grad - mean_vec
    
    # 如果 z 的维度大于3，在其余维度补零
    if z_d > 3:
        zeros_pad = torch.zeros((z.size(0), z_d - 3), device=grad.device, dtype=grad.dtype)
        grad = torch.cat([grad, zeros_pad], dim=1)  # [B*N, D]
    
    # 计算步长
    gamma_expanded = gamma[batch_indices].unsqueeze(-1)  # [B*N, 1]
    step = step_scale * torch.sqrt(torch.sigmoid(gamma_expanded))
    
    # 更新 z
    z = z - step * grad
    
    return z


def guidence_with_skeleton_indexed_v2(z, skeleton, batch_indices, gamma, step_scale=20.0):
    """
    使用 skeleton 对 z 的前三维坐标进行引导更新，适用于 soft_chamfer_indexed。
    优化版本：更高效的批处理实现。
    
    参数:
    - z: [B*N, D] 张量，包含所有样本的节点特征
    - skeleton: [M, 3] 张量，骨架点坐标
    - batch_indices: [B*N] 张量，标识每个节点属于哪个样本
    - gamma: [B] 张量，引导强度参数                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 
    - step_scale: 步长缩放因子
    
    返回:
    - z: 更新后的 [B*N, D] 张量
    """
    z_d = z.shape[1]
    n_samples = batch_indices.max().item() + 1
    
    with torch.enable_grad():
        x = z[:, :3].detach().requires_grad_(True)  # [B*N, 3]
        
        # 创建 skeleton 的 batch 索引，每个样本使用相同的 skeleton
        skeleton_batch_indices = torch.arange(n_samples, device=skeleton.device)
        skeleton_batch_indices = skeleton_batch_indices.repeat_interleave(skeleton.size(0))
        
        # 计算相似度
        similarity = soft_chamfer_indexed(x, skeleton, batch_indices, skeleton_batch_indices)
        
        # 计算梯度
        grad = torch.autograd.grad(similarity, x, create_graph=False, retain_graph=False)[0]  # [B*N, 3]
    
    # 使用 scatter 操作进行高效的批处理中心化
    # 计算每个样本的梯度均值
    batch_grad_sum = torch.zeros(n_samples, 3, device=grad.device, dtype=grad.dtype)
    batch_count = torch.zeros(n_samples, 1, device=grad.device, dtype=grad.dtype)
    
    # 使用 scatter_add 计算每个 batch 的梯度和计数
    batch_grad_sum.scatter_add_(0, batch_indices.unsqueeze(-1).expand(-1, 3), grad)
    batch_count.scatter_add_(0, batch_indices.unsqueeze(-1), torch.ones_like(batch_indices, dtype=grad.dtype).unsqueeze(-1))
    
    # 计算均值（避免除零）
    batch_count = batch_count.clamp_min(1.0)
    batch_grad_mean = batch_grad_sum / batch_count  # [B, 3]
    
    # 从每个样本的梯度中减去对应的均值
    grad = grad - batch_grad_mean[batch_indices]  # [B*N, 3]
    
    # 如果 z 的维度大于3，在其余维度补零
    if z_d > 3:
        zeros_pad = torch.zeros((z.size(0), z_d - 3), device=grad.device, dtype=grad.dtype)
        grad = torch.cat([grad, zeros_pad], dim=1)  # [B*N, D]
    
    # 计算步长
    gamma_expanded = gamma[batch_indices].unsqueeze(-1)  # [B*N, 1]
    step = step_scale * torch.sqrt(torch.sigmoid(gamma_expanded))
    
    # 更新 z
    z = z - step * grad
    
    return z

def VAB_2nd_order_batched(centers_1, centers_2, alphas_1, alphas_2, prefactors_1, prefactors_2, mask_1=None, mask_2=None):
    # 距离平方 [B,N,M]
    dist_squared = torch.cdist(centers_1, centers_2) ** 2.0  # [B,N,M]
    R2 = dist_squared  # [B,N,M]

    # 正确的广播到 [B,N,M]
    prefactor1_prod_prefactor2 = (prefactors_1.unsqueeze(2) * prefactors_2.unsqueeze(1))  # [B,N,M]
    alpha1_prod_alpha2 = (alphas_1.unsqueeze(2) * alphas_2.unsqueeze(1))  # [B,N,M]
    alpha1_sum_alpha2 = (alphas_1.unsqueeze(2) + alphas_2.unsqueeze(1))  # [B,N,M]

    # 规范化掩码到 centers 的形状
    B, N, M = dist_squared.shape
    if mask_1 is not None:
        mask_1 = mask_1.squeeze(-1) if mask_1.dim() == 3 else mask_1  # [B, n1]
        n1 = mask_1.size(1)
        if n1 != N:
            if n1 < N:
                pad = torch.zeros((B, N - n1), device=mask_1.device, dtype=mask_1.dtype)
                mask_1 = torch.cat([mask_1, pad], dim=1)
            else:
                mask_1 = mask_1[:, :N]
    else:
        mask_1 = torch.ones((B, N), device=centers_1.device, dtype=prefactors_1.dtype)

    if mask_2 is not None:
        mask_2 = mask_2.squeeze(-1) if mask_2.dim() == 3 else mask_2  # [B, m1]
        m1 = mask_2.size(1)
        if m1 != M:
            if m1 < M:
                pad = torch.zeros((B, M - m1), device=mask_2.device, dtype=mask_2.dtype)
                mask_2 = torch.cat([mask_2, pad], dim=1)
            else:
                mask_2 = mask_2[:, :M]
    else:
        mask_2 = torch.ones((B, M), device=centers_2.device, dtype=prefactors_2.dtype)

    # 组合为 [B,N,M] 掩码
    mask_NM = mask_1.unsqueeze(2) * mask_2.unsqueeze(1)  # [B,N,M]

    weighted = (np.pi ** 1.5) * prefactor1_prod_prefactor2
    weighted = weighted * torch.exp(-(alpha1_prod_alpha2 / alpha1_sum_alpha2) * R2) / (alpha1_sum_alpha2 ** 1.5)
    weighted = weighted * mask_NM

    VAB_2nd_order = weighted.sum(dim=2).sum(dim=1)
    return VAB_2nd_order

def shape_tanimoto_batched(centers_1, centers_2, alphas_1, alphas_2, prefactors_1, prefactors_2, mask_1=None, mask_2=None):
    VAA = VAB_2nd_order_batched(centers_1, centers_1, alphas_1, alphas_1, prefactors_1, prefactors_1, mask_1, mask_1)
    VBB = VAB_2nd_order_batched(centers_2, centers_2, alphas_2, alphas_2, prefactors_2, prefactors_2, mask_2, mask_2)
    VAB = VAB_2nd_order_batched(centers_1, centers_2, alphas_1, alphas_2, prefactors_1, prefactors_2, mask_1, mask_2)
    return VAB / (VAA + VBB - VAB)


def get_ROCS(centers_1, centers_2, n_samples, prefactor = 1.0, alpha = 1.0, mask_1=None, mask_2=None):
    """
    计算 ROCS (Rapid Overlay of Chemical Structures) 相似度。
    支持掩码，只考虑有效节点。
    """
    prefactors_1 = torch.ones((n_samples, centers_1.shape[1]), device=centers_1.device) * prefactor
    prefactors_2 = torch.ones((n_samples, centers_2.shape[1]), device=centers_1.device) * prefactor
    alphas_1 = torch.ones((n_samples, prefactors_1.shape[1]), device=centers_1.device) * alpha
    alphas_2 = torch.ones((n_samples, prefactors_2.shape[1]), device=centers_1.device) * alpha

    tanimoto = shape_tanimoto_batched(centers_1, centers_2, alphas_1, alphas_2, prefactors_1, prefactors_2, mask_1, mask_2)
    return tanimoto


def guidence_with_skeleton_tanimoto(z, skeleton, node_mask, n_samples, n_nodes, gamma, step_scale=100.0):
    """
    使用 skeleton 对 z 的前三维坐标进行 Tanimoto 引导更新。
    - 去除硬编码步长，增加 step_scale；
    - 去除打印；
    - 掩码与中心化向量化；
    - 保持梯度仅对坐标生效，并在其余维度补零。
    """
    z_d = z.shape[2]
    expanded_skeleton = skeleton.unsqueeze(0).expand(n_samples, -1, -1)
    with torch.enable_grad():
        x = z[:, :, :3].detach().requires_grad_(True)
        similarity = get_ROCS(x, expanded_skeleton, n_samples, mask_1=node_mask)
        similarity = similarity.mean()
        print("Similarity:", similarity.item())
        grad = torch.autograd.grad(similarity, x, create_graph=False, retain_graph=False)[0]

    grad = grad * node_mask  # [B,N,3]
    mean_vec = (grad * node_mask).sum(dim=1, keepdim=True)
    denom = node_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_vec = mean_vec / denom
    grad = grad - mean_vec  # 中心化，仅前三维

    if z_d > 3:
        zeros_pad = torch.zeros((n_samples, n_nodes, z_d - 3), device=grad.device, dtype=grad.dtype)
        grad = torch.cat([grad, zeros_pad], dim=2)
    grad = grad * node_mask

    gamma = gamma.unsqueeze(2)
    step = step_scale * torch.sqrt(torch.sigmoid(gamma))
    z = z + step * grad

    return z


def mesh_shape_guidance(use_mesh_data, pred_ligand_pos, inside_th=0.4, outside_th=0.2):
    mesh, point_clouds, kdtree = use_mesh_data
    pred_ligand_pos_numpy = np.array(pred_ligand_pos.cpu().detach().numpy())

    contained = mesh.contains(pred_ligand_pos_numpy)
    dists, point_idxs = kdtree.query(pred_ligand_pos_numpy)

    within_mesh_points = pred_ligand_pos_numpy[contained & (dists.squeeze(1) >= inside_th), :]
    new_kdtree = KDTree(within_mesh_points)

    outmesh_idxs = np.where(~contained | (dists.squeeze(1) < outside_th))[0]
    outmesh_points = pred_ligand_pos_numpy[outmesh_idxs, :]

    # 检查是否有需要引导的点
    if len(outmesh_points) == 0:
        return np.array([]), np.array([]), within_mesh_points

    dists, point_idxs = new_kdtree.query(outmesh_points, k=3)

    return outmesh_idxs, point_idxs, within_mesh_points


def guidence_with_mesh(z, use_mesh_data,nodemask, scale_w=1.0, scale=1.0):
    x = z[:, :, :3]
    x = x.view(-1, 3)
    nodemask = nodemask.bool()
    with torch.enable_grad():
        pos0_from_e = x[nodemask.view(-1)].detach().requires_grad_(True)

        outmesh_idxs_global, point_idxs, within_mesh_points = mesh_shape_guidance(
            use_mesh_data, pos0_from_e
        )

        if len(outmesh_idxs_global) > 0:
            target = torch.tensor(np.mean(within_mesh_points[point_idxs, :], axis=1)).to(pos0_from_e.device)

            loss = ((pos0_from_e[outmesh_idxs_global, :] - target.detach()) ** 2).sum()
            grad = torch.autograd.grad(loss, pos0_from_e)[0]

            scale = scale * scale_w

    if len(outmesh_idxs_global) > 0:
        pos0_from_e[outmesh_idxs_global, :] = pos0_from_e[outmesh_idxs_global, :] - scale * grad[outmesh_idxs_global, :].detach()
    pos0_from_e -= pos0_from_e.mean(dim=0, keepdim=True)

    restore = torch.zeros(z.shape[0], z.shape[1], 3, device=z.device)
    true_indices_flat = nodemask.view(-1).nonzero(as_tuple=True)[0]
    restore = restore.view(-1, 3)
    restore[true_indices_flat, :] = pos0_from_e
    restore = restore.view(z.shape[0], z.shape[1], 3)
    restore = restore * nodemask
    mean_vec = (restore * nodemask).sum(dim=1, keepdim=True)
    denom = nodemask.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_vec = mean_vec / denom
    restore = restore - mean_vec  # 中心化，仅前三维
    z[:, :, :3] = restore
    z = z * nodemask
    return z


    # def save_grad(grad):
#     global grad_of_y
#     grad_of_y = grad
# def guidence_with_skeleton(z, skeleton, node_mask, n_samples, n_nodes):
#     x = z[:,:,:3].clone()
#     x.requires_grad = True
#     for i in range(n_samples):
#         point_cloud = x[i][node_mask[i].squeeze(1) == 1]
#         point_cloud.register_hook(save_grad)
#         similarity = soft_chamfer(point_cloud, skeleton)
#         similarity.backward(retain_graph=True)
#         del similarity
#         valid_mask = node_mask[i].squeeze(1) == 1
#         grad = torch.zeros((n_nodes, 9), device=z.device)
#         grad[valid_mask, 0:3] = grad_of_y
#
#         # 去均值（仅对有效位置的前3维做中心化）
#         mean_offset = grad[valid_mask, 0:3].mean(dim=0)
#         grad[valid_mask, 0:3] -= mean_offset
#         z[i] += 0.1 * grad
#         z[i] = z[i] * node_mask[i]
#     return z
# def guidence_with_skeleton(z, skeleton, node_mask, n_samples, n_nodes):
#     x = z[:, :, :3].detach().requires_grad_(True)  # 分离坐标并允许梯度
#     active_masks = node_mask.squeeze(-1).bool()  # (B, N)
#
#     # 批量提取有效点云
#     point_clouds = [x[i][active_masks[i]] for i in range(n_samples)]
#
#     # 批量计算相似度
#     similarities = []
#     for pc in point_clouds:
#         similarities.append(soft_chamfer(pc, skeleton))
#     total_similarity = torch.stack(similarities).mean()
#
#     # 单次反向传播
#     total_similarity.backward()
#
#     # 提取梯度
#     grad = torch.zeros_like(z)
#     for i in range(n_samples):
#         valid_nodes = active_masks[i]
#         grad[i, valid_nodes, :3] = x.grad[i][valid_nodes]  # 直接使用 x 的梯度
#
#     # 更新 z
#     grad -= grad.mean(dim=1, keepdim=True)
#     z = z + 0.1 * grad
#     z = z * node_mask  # 确保无效节点置零
#
#     # 清理梯度
#     x.grad = None
#     return z


# def convert_to_torchmd_format(positions, node_mask):
#     # positions: [B, N, 3]
#     # node_mask: [B, N] or [B, N, 1]
#     B, N, _ = positions.shape

#     if node_mask.ndim == 3:
#         node_mask = node_mask.squeeze(-1)  # [B, N]

#     # Flatten all batches
#     positions = positions.reshape(-1, 3)     # [B*N, 3]
#     node_mask = node_mask.reshape(-1)        # [B*N]

#     # Only keep valid atoms
#     valid_pos = positions[node_mask.bool()]  # [num_valid_atoms, 3]

#     # Compute batch indices
#     batch_ids = torch.arange(B, device='cuda').unsqueeze(1).repeat(1, N).reshape(-1)  # [B*N]
#     batch = batch_ids[node_mask.bool()]  # [num_valid_atoms]

#     return valid_pos, batch


# def guidence_with_mdnet(z, skeleton, node_mask, n_samples, n_nodes, model):
#     model.eval()
#     with torch.enable_grad():
#         x = z[:,:,:3]
#         node = torch.full((skeleton.shape[0],), 6, dtype=torch.long, device='cuda')
#         batch = torch.full((skeleton.shape[0],), 0, dtype=torch.long, device='cuda')
#         skeleton_feats, _, _, _, _ = model.representation_model(node, skeleton, batch)
#         x, molecule_batch = convert_to_torchmd_format(x, node_mask)
#         x = x.detach().requires_grad_(True)
#         atom = torch.full((x.shape[0],), 6, dtype=torch.long, device='cuda')
#         molecule_feats, _, _, _, _ = model.representation_model(atom, x, molecule_batch)
#         # 聚合每个分子的特征为 [num_molecules, D]
#         molecule_feats_pooled = scatter_mean(molecule_feats, molecule_batch, dim=0)  # [num_molecules, D]

#         # 聚合 skeleton_feats 为一个全局表示，e.g., 平均
#         skeleton_feat_global = skeleton_feats.mean(dim=0, keepdim=True)  # [1, D]

#         # 计算余弦相似度
#         similarity = F.cosine_similarity(molecule_feats_pooled, skeleton_feat_global, dim=1)
#         similarity_scalar = similarity.mean()# [num_molecules]
#         print(similarity_scalar)
#         grad = torch.autograd.grad(similarity_scalar, x, create_graph=True)[0]
#     node_mask_flat = node_mask.squeeze(-1).bool().view(-1)  # (B*N,)
#     num_valid_nodes = node_mask_flat.sum()

#     # 初始化为全 0，形状为 (B, N, 3)
#     restored_grad = torch.zeros((n_samples * n_nodes, 3), device=grad.device)
#     restored_grad[node_mask_flat] = grad  # 填入有效节点的梯度

#     # reshape 成 (B, N, 3)
#     grad = restored_grad.view(n_samples, n_nodes, 3)
#     zeros_pad = torch.zeros((n_samples, n_nodes, 6), device=grad.device)
#     grad = torch.cat([grad, zeros_pad], dim=2)
#     grad = grad * node_mask

#     mask_bool = node_mask.squeeze(-1).bool()  # [B, N]

#     for b in range(n_samples):
#         valid = mask_bool[b]  # 形状 [N]
#         if valid.any():
#             mean_vec = grad[b, valid, :3].mean(dim=0)  # [3]
#             grad[b, valid, :3] -= mean_vec  # 中心化

#     z += 10 * grad

#     return z

def guidence_with_skeleton_tanimoto_simple(z, skeleton, batch, gamma, step_scale=200.0):
    """
    使用 skeleton 对 z 进行 Tanimoto 引导更新。
    输入维度: z [N*batch, 3], skeleton [N, 3], batch [N*batch]
    使用 batch 标识来区分不同批次的节点，无需额外的 mask。
    """
    with torch.enable_grad():
        x = z.detach().requires_grad_(True)
        
        # 计算每个 batch 的 Tanimoto 相似度
        similarities = []
        unique_batches = torch.unique(batch)
        
        for b in unique_batches:
            # 获取当前 batch 的节点
            batch_mask = (batch == b)
            batch_nodes = x[batch_mask]  # [n_nodes_in_batch, 3]
            
            if batch_nodes.shape[0] > 0:
                # 计算当前 batch 与 skeleton 的相似度
                similarity = get_ROCS_simple(batch_nodes.unsqueeze(0), skeleton.unsqueeze(0))
                similarities.append(similarity)
        
        # 计算平均相似度
        if similarities:
            total_similarity = torch.stack(similarities).mean()
        else:
            total_similarity = torch.tensor(0.0, device=z.device, requires_grad=True)
        
        print("Similarity:", total_similarity.item())
        grad = torch.autograd.grad(total_similarity, x, create_graph=False, retain_graph=False)[0]

    # 对每个 batch 分别进行中心化
    grad_centered = torch.zeros_like(grad)
    for b in unique_batches:
        batch_mask = (batch == b)
        batch_grad = grad[batch_mask]
        
        if batch_grad.shape[0] > 0:
            # 计算当前 batch 的梯度均值
            mean_grad = batch_grad.mean(dim=0, keepdim=True)
            # 中心化
            grad_centered[batch_mask] = batch_grad - mean_grad

    # 应用步长更新
    gamma = gamma.unsqueeze(1)  # [N*batch, 1]
    step = step_scale * torch.sqrt(torch.sigmoid(gamma))
    z = z + step * grad_centered

    return z


def get_ROCS_simple(centers_1, centers_2, prefactor=1.0, alpha=1.0):
    """
    简化版 ROCS 计算，用于单个 batch 的情况。
    输入: centers_1 [1, N1, 3], centers_2 [1, N2, 3]
    """
    n_samples = 1
    N1, N2 = centers_1.shape[1], centers_2.shape[1]
    
    prefactors_1 = torch.ones((n_samples, N1), device=centers_1.device) * prefactor
    prefactors_2 = torch.ones((n_samples, N2), device=centers_2.device) * prefactor
    alphas_1 = torch.ones((n_samples, N1), device=centers_1.device) * alpha
    alphas_2 = torch.ones((n_samples, N2), device=centers_2.device) * alpha

    tanimoto = shape_tanimoto_batched(centers_1, centers_2, alphas_1, alphas_2, prefactors_1, prefactors_2)
    return tanimoto


def guidence_with_skeleton_tanimoto_vectorized(z, skeleton, batch, gamma, step_scale=200.0):
    """
    向量化版本的 Tanimoto 引导，更高效地处理 N*batch, 3 维度的输入。
    使用 batch 标识进行分组计算。
    """
    with torch.enable_grad():
        x = z.detach().requires_grad_(True)
        
        # 计算每个 batch 的相似度
        unique_batches = torch.unique(batch)
        batch_similarities = []
        
        for b in unique_batches:
            batch_mask = (batch == b)
            batch_nodes = x[batch_mask]
            
            if batch_nodes.shape[0] > 0:
                # 扩展 skeleton 到当前 batch 大小
                expanded_skeleton = skeleton.unsqueeze(0).expand(1, -1, -1)
                batch_nodes_expanded = batch_nodes.unsqueeze(0)  # [1, n_nodes, 3]
                
                similarity = get_ROCS_simple(batch_nodes_expanded, expanded_skeleton)
                batch_similarities.append(similarity)
        
        # 计算总相似度
        if batch_similarities:
            total_similarity = torch.stack(batch_similarities).mean()
        else:
            total_similarity = torch.tensor(0.0, device=z.device, requires_grad=True)
        
        print("Similarity:", total_similarity.item())
        grad = torch.autograd.grad(total_similarity, x, create_graph=False, retain_graph=False)[0]

    # 向量化中心化处理
    grad_centered = torch.zeros_like(grad)
    
    # 使用 scatter 操作进行高效的 batch 中心化
    for b in unique_batches:
        batch_mask = (batch == b)
        batch_grad = grad[batch_mask]
        
        if batch_grad.shape[0] > 0:
            # 计算当前 batch 的梯度均值
            mean_grad = batch_grad.mean(dim=0, keepdim=True)
            # 中心化并更新
            grad_centered[batch_mask] = batch_grad - mean_grad

    # 应用步长更新
    gamma = gamma.unsqueeze(1)  # [N*batch, 1]
    step = step_scale * torch.sqrt(torch.sigmoid(gamma))
    z = z + step * grad_centered

    return z