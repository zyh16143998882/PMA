import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_
from logger import get_missing_parameters_message, get_unexpected_parameters_message

from pointnet2_ops import pointnet2_utils
from knn_cuda import KNN
from pointnet2_utils import PointNetFeaturePropagation
from mamba_pma.modules.mamba_simple import Mamba
import math
import numpy as np

def fps(data, number):
    '''
        data B N 3
        number int
    '''
    fps_idx = pointnet2_utils.furthest_point_sample(data, number)
    fps_data = pointnet2_utils.gather_operation(data.transpose(1, 2).contiguous(), fps_idx).transpose(1, 2).contiguous()
    return fps_data


def round_to_int_32(data):
    """
    Takes a Numpy array of float values between
    -1 and 1, and rounds them to significant
    32-bit integer values, to be used in the
    morton code computation

    :param data: multidimensional numpy array
    :return: same as data but in 32-bit int format
    """
    # first we rescale points to 0-512
    min_data = np.abs(np.min(data)-0.5)
    data = 256*(data + min_data)
    # now convert to int
    data = np.round(2 ** 21 - data).astype(dtype=np.int32)

    return data


def split_by_3(x):
    """
    Method to separate bits of a 32-bit integer
    by 3 positions apart, using the magic bits
    https://www.forceflow.be/2013/10/07/morton-encodingdecoding-through-bit-interleaving-implementations/

    :param x: 32-bit integer
    :return: x with bits separated
    """
    # we only look at 21 bits, since we want to generate
    # a 64-bit code eventually (3 x 21 bits = 63 bits, which
    # is the maximum we can fit in a 64-bit code)
    x &= 0x1fffff  # only take first 21 bits
    # shift left 32 bits, OR with self, and 00011111000000000000000000000000000000001111111111111111
    x = (x | (x << 32)) & 0x1f00000000ffff
    # shift left 16 bits, OR with self, and 00011111000000000000000011111111000000000000000011111111
    x = (x | (x << 16)) & 0x1f0000ff0000ff
    # shift left 8 bits, OR with self, and 0001000000001111000000001111000000001111000000001111000000000000
    x = (x | (x << 8)) & 0x100f00f00f00f00f
    # shift left 4 bits, OR with self, and 0001000011000011000011000011000011000011000011000011000100000000
    x = (x | (x << 4)) & 0x10c30c30c30c30c3
    # shift left 2 bits, OR with self, and 0001001001001001001001001001001001001001001001001001001001001001
    x = (x | (x << 2)) & 0x1249249249249249

    return x


def get_z_order(x, y, z):
    """
    Given 3 arrays of corresponding x, y, z
    coordinates, compute the morton (or z) code for
    each point and return an index array
    We compute the Morton order as follows:
        1- Split all coordinates by 3 (add 2 zeros between bits)
        2- Shift bits left by 1 for y and 2 for z
        3- Interleave x, shifted y, and shifted z
    The mordon order is the final interleaved bit sequence

    :param x: x coordinates
    :param y: y coordinates
    :param z: z coordinates
    :return: index array with morton code
    """
    res = 0
    res |= split_by_3(x) | split_by_3(y) << 1 | split_by_3(z) << 2

    return res


def get_z_values(data):
    """
    Computes the z values for a point array
    :param data: Nx3 array of x, y, and z location

    :return: Nx1 array of z values
    """
    points_round = round_to_int_32(data)  # convert to int
    z = get_z_order(points_round[:, 0], points_round[:, 1], points_round[:, 2])

    return z

class Encoder_large(nn.Module):  # Embedding module
    def __init__(self, encoder_channel):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 1024, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(2048, 2048, 1),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Conv1d(2048, self.encoder_channel, 1)
        )

    def forward(self, point_groups):
        '''
            point_groups : B G N 3
            -----------------
            feature_global : B G C
        '''
        bs, g, n, _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, 3)
        # encoder
        feature = self.first_conv(point_groups.transpose(2, 1))  # BG 256 n
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]  # BG 256 1
        feature = torch.cat(
            [feature_global.expand(-1, -1, n), feature], dim=1)  # BG 512 n
        feature = self.second_conv(feature)  # BG 1024 n
        feature_global = torch.max(feature, dim=2, keepdim=False)[0]  # BG 1024
        return feature_global.reshape(bs, g, self.encoder_channel)

class Encoder_small(nn.Module):  # Embedding module
    def __init__(self, encoder_channel):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.encoder_channel, 1)
        )

    def forward(self, point_groups):
        '''
            point_groups : B G N 3
            -----------------
            feature_global : B G C
        '''
        bs, g, n, _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, 3)
        # encoder
        feature = self.first_conv(point_groups.transpose(2, 1))
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]
        feature = torch.cat(
            [feature_global.expand(-1, -1, n), feature], dim=1)
        feature = self.second_conv(feature)
        feature_global = torch.max(feature, dim=2, keepdim=False)[0]
        return feature_global.reshape(bs, g, self.encoder_channel)


def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst
    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist

def knn_point(nsample, xyz, new_xyz):
    """
    Input:
        nsample: max sample number in local region
        xyz: all points, [B, N, C]
        new_xyz: query points, [B, S, C]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    sqrdists = square_distance(new_xyz, xyz)
    _, group_idx = torch.topk(sqrdists, nsample, dim=-1, largest=False, sorted=False)
    return group_idx

class Group(nn.Module):
    def __init__(self, num_group, group_size):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size

    def simplied_morton_sorting(self, xyz, center):
        '''
        Simplifying the Morton code sorting to iterate and set the nearest patch to the last patch as the next patch, we found this to be more efficient.
        '''
        batch_size, num_points, _ = xyz.shape
        distances_batch = torch.cdist(center, center)
        distances_batch[:, torch.eye(self.num_group).bool()] = float("inf")
        idx_base = torch.arange(
            0, batch_size, device=xyz.device) * self.num_group
        sorted_indices_list = []
        sorted_indices_list.append(idx_base)
        distances_batch = distances_batch.view(batch_size, self.num_group, self.num_group).transpose(
            1, 2).contiguous().view(batch_size * self.num_group, self.num_group)
        distances_batch[idx_base] = float("inf")
        distances_batch = distances_batch.view(
            batch_size, self.num_group, self.num_group).transpose(1, 2).contiguous()
        for i in range(self.num_group - 1):
            distances_batch = distances_batch.view(
                batch_size * self.num_group, self.num_group)
            distances_to_last_batch = distances_batch[sorted_indices_list[-1]]
            closest_point_idx = torch.argmin(distances_to_last_batch, dim=-1)
            closest_point_idx = closest_point_idx + idx_base
            sorted_indices_list.append(closest_point_idx)
            distances_batch = distances_batch.view(batch_size, self.num_group, self.num_group).transpose(
                1, 2).contiguous().view(batch_size * self.num_group, self.num_group)
            distances_batch[closest_point_idx] = float("inf")
            distances_batch = distances_batch.view(
                batch_size, self.num_group, self.num_group).transpose(1, 2).contiguous()
        sorted_indices = torch.stack(sorted_indices_list, dim=-1)
        sorted_indices = sorted_indices.view(-1)
        return sorted_indices

    def morton_sorting(self, xyz, center):
        batch_size, num_points, _ = xyz.shape
        all_indices = []
        for index in range(batch_size):
            points = center[index]
            z = get_z_values(points.cpu().numpy())
            idxs = np.zeros((self.num_group), dtype=np.int32)
            temp = np.arange(self.num_group)
            z_ind = np.argsort(z[temp])
            idxs = temp[z_ind]
            all_indices.append(idxs)
        all_indices = torch.tensor(all_indices, device=xyz.device)

        idx_base = torch.arange(
            0, batch_size, device=xyz.device).view(-1, 1) * self.num_group
        sorted_indices = all_indices + idx_base
        sorted_indices = sorted_indices.view(-1)

    def forward(self, xyz):
        '''
            input: B N 3
            ---------------------------
            output: B G M 3
            center : B G 3
        '''
        batch_size, num_points, _ = xyz.shape
        # fps the centers out
        center = fps(xyz, self.num_group)  # B G 3
        # knn to get the neighborhood
        idx = knn_point(self.group_size, xyz, center)
        assert idx.size(1) == self.num_group
        assert idx.size(2) == self.group_size
        idx_base = torch.arange(
            0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)
        neighborhood = xyz.view(batch_size * num_points, -1)[idx, :]
        neighborhood = neighborhood.view(
            batch_size, self.num_group, self.group_size, 3).contiguous()
        # normalize
        neighborhood = neighborhood - center.unsqueeze(2)

        # can utilize morton_sorting by choosing morton_sorting function
        sorted_indices = self.simplied_morton_sorting(xyz, center)

        neighborhood = neighborhood.view(
            batch_size * self.num_group, self.group_size, 3)[sorted_indices, :, :]
        neighborhood = neighborhood.view(
            batch_size, self.num_group, self.group_size, 3).contiguous()
        center = center.view(
            batch_size * self.num_group, 3)[sorted_indices, :]
        center = center.view(
            batch_size, self.num_group, 3).contiguous()

        return neighborhood, center


# Transformers
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C //
                                  self.num_heads).permute(2, 0, 3, 1, 4)
        # make torchscript happy (cannot use tensor as tuple)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx

def get_graph_feature(x, k=20, idx=None):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        idx = knn(x, k=k)
    device = torch.device('cuda')

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points

    idx = idx + idx_base  # torch.Size([1, 64, 20])

    idx = idx.view(-1)

    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()

    return feature

class LAL(nn.Module):
    def __init__(self, dim=512, d_state=128, downrate=8, gcn_k=20):
        super(LAL, self).__init__()
        self.k = gcn_k
        self.dim = dim
        self.bn1 = nn.BatchNorm2d(int(self.dim // downrate))
        self.bn2 = nn.BatchNorm1d(d_state)

        act_mod = nn.LeakyReLU
        act_mod_args = {'negative_slope': 0.2}

        self.conv1 = nn.Sequential(nn.Conv2d(self.dim * 2, int(self.dim // downrate), kernel_size=1, bias=False),
                                   self.bn1,
                                   act_mod(**act_mod_args),
                                   )
        self.conv2 = nn.Sequential(nn.Conv1d(int(self.dim // downrate), d_state, kernel_size=1, bias=False),
                                   self.bn2,
                                   act_mod(**act_mod_args))
        self.soft = nn.LogSoftmax(dim=-1)

    def forward(self, x, center):
        x = x.permute(0, 2, 1)
        x = get_graph_feature(x, k=self.k, idx=center)      # B 2C N K  * local graph

        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]                # B C N * global graph  C=96
        x1 = self.conv2(x1)

        x = x1.permute(0, 2, 1)
        x = self.soft(x)

        return x

class Block(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(Block, self).__init__()
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.ln_2 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.cls_norm = nn.LayerNorm(embed_dim)

    def forward(self, x, attn_mask, feats):

        x = self.ln_1(x)
        # a, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        a, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        x = x + a
        m = self.mlp(self.ln_2(x))
        x = x + m
        feats.append(self.cls_norm(x.transpose(0, 1)[:,2:]).unsqueeze(1))
        return x


class GPT_extractor(nn.Module):
    def __init__(
        self, embed_dim, num_heads, num_layers, trans_dim, group_size, num_group, downrate, gcn_k
    ):
        super(GPT_extractor, self).__init__()

        self.embed_dim = embed_dim
        self.trans_dim = trans_dim
        self.group_size = group_size
        self.depth = num_layers

        # start of sequence token
        self.sos = torch.nn.Parameter(torch.zeros(embed_dim))
        nn.init.normal_(self.sos)

        self.d_state = num_group
        self.downrate = downrate
        self.gcn_k = gcn_k
        
        self.cls_route = LAL(self.trans_dim, self.d_state, downrate=self.downrate, gcn_k=self.gcn_k)
        self.cls_emb = nn.Sequential(
            nn.Linear(self.d_state, 64),
            nn.GELU(),
            nn.Linear(64, self.d_state),
        )
        self.cls_feat = Mamba(d_model=self.trans_dim, d_state=self.d_state, expand=1, use_fast_path=False)

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(Block(embed_dim, num_heads))

        self.ln_f = nn.LayerNorm(embed_dim)

        self.cls_norm = nn.LayerNorm(self.trans_dim)

    def feature_shuffle(self, x, index):
        dim = index.dim()
        assert x.shape[:dim] == index.shape, "x ({:}) and index ({:}) shape incompatible".format(x.shape, index.shape)

        for _ in range(x.dim() - index.dim()):
            index = index.unsqueeze(-1)
        index = index.expand(x.shape)

        shuffled_x = torch.gather(x, dim=dim - 1, index=index)
        return shuffled_x
    
    def index_reverse(self, index):
        index_r = torch.zeros_like(index)
        ind = torch.arange(0, index.shape[-1]).to(index.device)
        for i in range(index.shape[0]):
            index_r[i, index[i, :]] = ind
        return index_r

    def forward(self, h, pos, attn_mask, center, eval=False):
        """
        Expect input as shape [sequence len, batch]
        If classify, return classification logits
        """
        batch, length, C = h.shape

        h = h.transpose(0, 1)
        pos = pos.transpose(0, 1)

        # prepend sos token
        sos = torch.ones(1, batch, self.embed_dim, device=h.device) * self.sos
        
        h = torch.cat([sos, h], axis=0)

        # transformer
        feats = []
        for layer in self.layers:
            h = layer(h + pos, attn_mask, feats)
        feats = torch.cat(feats, dim=1)  # B L N C

        h = self.ln_f(h)
        h = h.transpose(0, 1)
        h = self.cls_norm(h)

        B, L, N, C = feats.shape
        c_add = feats
        idx = knn(center.permute(0, 2, 1), k=self.gcn_k).unsqueeze(dim=1).repeat_interleave(self.depth, dim=1).reshape(B*L,N,-1)
        c_add = self.cls_route(c_add.reshape(B*L,N,-1), idx).reshape(B, L, N, -1)
        softmax_output = torch.softmax(c_add, dim=-1)
        cls_policy = torch.nn.functional.one_hot(torch.argmax(softmax_output.detach(), dim=-1), num_classes=c_add.shape[-1]).float()
        c_add = self.cls_emb(softmax_output).reshape(B, L, N, -1)
        # 对B*L N C的feats进行排序
        detached_index = torch.argmax(cls_policy, dim=-1, keepdim=False).view(B*L, N)  # [B, HW]
        _, x_sort_indices = torch.sort(detached_index, dim=-1, stable=True)
        x_sort_indices_reverse = self.index_reverse(x_sort_indices)
        feats = self.feature_shuffle(feats.reshape(B*L, N, C), x_sort_indices).reshape(B, L*N, C)  # b, n, c3
        c_add = c_add.reshape(B, L*N, -1)
        feats = self.cls_feat(feats, c_add.permute(0,2,1)).reshape(B*L, N, C)
        feats = self.feature_shuffle(feats, x_sort_indices_reverse).reshape(B, L, N, C)
  
        return h[:,1:], feats



def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx


def get_graph_feature(x, k=20, idx=None):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        idx = knn(x, k=k)
    device = torch.device('cuda')

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points

    idx = idx + idx_base  # torch.Size([1, 64, 20])

    idx = idx.view(-1)

    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()

    return feature

class LAL(nn.Module):
    def __init__(self, dim=512, d_state=128, downrate=8, gcn_k=20):
        super(LAL, self).__init__()
        self.k = gcn_k
        self.dim = dim
        self.bn1 = nn.BatchNorm2d(int(self.dim // downrate))
        self.bn2 = nn.BatchNorm1d(d_state)

        act_mod = nn.LeakyReLU
        act_mod_args = {'negative_slope': 0.2}

        self.conv1 = nn.Sequential(nn.Conv2d(self.dim * 2, int(self.dim // downrate), kernel_size=1, bias=False),
                                   self.bn1,
                                   act_mod(**act_mod_args),
                                   )
        self.conv2 = nn.Sequential(nn.Conv1d(int(self.dim // downrate), d_state, kernel_size=1, bias=False),
                                   self.bn2,
                                   act_mod(**act_mod_args))
        self.soft = nn.LogSoftmax(dim=-1)

    def forward(self, x, center):
        x = x.permute(0, 2, 1)
        x = get_graph_feature(x, k=self.k, idx=center)      # B 2C N K  * local graph

        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]                # B C N * global graph  C=96
        x1 = self.conv2(x1)

        x = x1.permute(0, 2, 1)
        x = self.soft(x)

        return x

class PositionEmbeddingCoordsSine(nn.Module):
    """Similar to transformer's position encoding, but generalizes it to
    arbitrary dimensions and continuous coordinates.

    Args:
        n_dim: Number of input dimensions, e.g. 2 for image coordinates.
        d_model: Number of dimensions to encode into
        temperature:
        scale:
    """

    def __init__(self, n_dim: int = 1, d_model: int = 256, temperature=10000, scale=None):
        super().__init__()

        self.n_dim = n_dim
        self.num_pos_feats = d_model // n_dim // 2 * 2
        self.temperature = temperature
        self.padding = d_model - self.num_pos_feats * self.n_dim

        if scale is None:
            scale = 1.0
        self.scale = scale * 2 * math.pi

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz: Point positions (*, d_in)

        Returns:
            pos_emb (*, d_out)
        """
        assert xyz.shape[-1] == self.n_dim

        dim_t = torch.arange(self.num_pos_feats,
                             dtype=torch.float32, device=xyz.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t,
                                     2, rounding_mode='trunc') / self.num_pos_feats)

        xyz = xyz * self.scale
        pos_divided = xyz.unsqueeze(-1) / dim_t
        pos_sin = pos_divided[..., 0::2].sin()
        pos_cos = pos_divided[..., 1::2].cos()
        pos_emb = torch.stack([pos_sin, pos_cos], dim=-
                              1).reshape(*xyz.shape[:-1], -1)

        # Pad unused dimensions with zeros
        pos_emb = F.pad(pos_emb, (0, self.padding))
        return pos_emb

class get_model(nn.Module):
    def __init__(self, cls_dim):
        super().__init__()

        self.trans_dim = 1024
        self.depth = 24
        self.drop_path_rate = 0.1
        self.num_heads = 16

        self.group_size = 32
        self.num_group = 128
        self.encoder_dims = 1024

        self.group_divider = Group(
            num_group=self.num_group, group_size=self.group_size)

        assert self.encoder_dims in [384, 768, 1024]
        if self.encoder_dims == 384:
            self.encoder = Encoder_small(encoder_channel=self.encoder_dims)
        else:
            self.encoder = Encoder_large(encoder_channel=self.encoder_dims)

        self.pos_embed = PositionEmbeddingCoordsSine(3, self.encoder_dims, 1.0)

        self.d_state = self.num_group
        self.downrate = 8
        self.gcn_k = 5

        self.cls_route = LAL(self.trans_dim, self.d_state, downrate=self.downrate, gcn_k=self.gcn_k)
        self.cls_emb = nn.Sequential(
            nn.Linear(self.d_state, 64),
            nn.GELU(),
            nn.Linear(64, self.d_state),
        )
        self.cls_feat = Mamba(d_model=self.trans_dim, d_state=self.d_state, expand=1, use_fast_path=False)
        self.cls_norm = nn.LayerNorm(self.trans_dim)
        self.cls_norm_feats = nn.LayerNorm(self.trans_dim)

        self.blocks = GPT_extractor(
            embed_dim=self.encoder_dims,
            num_heads=self.num_heads,
            num_layers=self.depth,
            trans_dim=self.trans_dim,
            group_size=self.group_size,
            num_group=self.num_group,
            downrate=self.downrate,
            gcn_k=self.gcn_k,
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
        self.cls_pos = nn.Parameter(torch.randn(1, 1, self.trans_dim))

        self.sos_pos = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
        trunc_normal_(self.cls_token, std=.02)
        trunc_normal_(self.cls_pos, std=.02)


        self.cls_label_conv = nn.Sequential(nn.Conv1d(16, 64, kernel_size=1, bias=False),
                                   nn.BatchNorm1d(64),
                                   nn.LeakyReLU(0.2))

        self.seg_depth = 3
        self.cls_propagations = nn.ModuleList()
        for i in range(self.seg_depth):
            self.cls_propagations.append(PointNetFeaturePropagation(in_channel=self.trans_dim + 3, mlp=[int(self.trans_dim//1.3), self.trans_dim]))

        self.cls_dim = cls_dim
        self.cls_convs1 = nn.Conv1d(9280, 1024, 1)
        self.cls_dp1 = nn.Dropout(0.5)
        self.cls_convs2 = nn.Conv1d(1024, 512, 1)
        self.cls_convs3 = nn.Conv1d(512, 256, 1)
        self.cls_convs4 = nn.Conv1d(256, self.cls_dim, 1)
        self.cls_bns1 = nn.BatchNorm1d(1024)
        self.cls_bns2 = nn.BatchNorm1d(512)
        self.cls_bns3 = nn.BatchNorm1d(256)

        self.cls_relu = nn.ReLU()


    def get_loss_acc(self, ret, gt):
        loss = self.loss_ce(ret, gt.long())
        pred = ret.argmax(-1)
        acc = (pred == gt).sum() / float(gt.size(0))
        return loss, acc * 100
    
    def feature_shuffle(self, x, index):
        dim = index.dim()
        assert x.shape[:dim] == index.shape, "x ({:}) and index ({:}) shape incompatible".format(x.shape, index.shape)

        for _ in range(x.dim() - index.dim()):
            index = index.unsqueeze(-1)
        index = index.expand(x.shape)

        shuffled_x = torch.gather(x, dim=dim - 1, index=index)
        return shuffled_x
    
    def index_reverse(self, index):
        index_r = torch.zeros_like(index)
        ind = torch.arange(0, index.shape[-1]).to(index.device)
        for i in range(index.shape[0]):
            index_r[i, index[i, :]] = ind
        return index_r

    def load_model_from_ckpt(self, bert_ckpt_path):
        if bert_ckpt_path is not None:
            ckpt = torch.load(bert_ckpt_path)
            base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

            for k in list(base_ckpt.keys()):
                if k.startswith('MAE_encoder'):
                    base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
                    del base_ckpt[k]
                elif k.startswith('base_model'):
                    base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
                    del base_ckpt[k]

            incompatible = self.load_state_dict(base_ckpt, strict=False)

            if incompatible.missing_keys:
                print('missing_keys')
                print(
                        get_missing_parameters_message(incompatible.missing_keys)
                    )
            if incompatible.unexpected_keys:
                print('unexpected_keys')
                print(
                        get_unexpected_parameters_message(incompatible.unexpected_keys)

                    )

            print(f'[Transformer] Successful Loading the ckpt from {bert_ckpt_path}')

    def forward(self, pts, cls_label):
        B, C, M = pts.shape
        pts = pts.transpose(-1, -2)
        neighborhood, center = self.group_divider(pts)
        group_input_tokens = self.encoder(neighborhood)  # B G N

        B, L, _ = group_input_tokens.shape


        cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)
        cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)

        pos = self.pos_embed(center)
        sos_pos = self.sos_pos.expand(group_input_tokens.size(0), -1, -1)
        pos = torch.cat([sos_pos, pos], dim=1)

        x = torch.cat((cls_tokens, group_input_tokens), dim=1)
        pos = torch.cat((cls_pos, pos), dim=1)

        attn_mask = torch.full(
            (L + 2, L + 2), -float("Inf"), device=group_input_tokens.device, dtype=group_input_tokens.dtype
        ).to(torch.bool)

        attn_mask = torch.triu(attn_mask, diagonal=1)

        # transformer
        x, feats = self.blocks(x, pos, attn_mask, center, eval)
        x = self.cls_norm(x)
        cls_token = x[:,0:1].permute(0,2,1).repeat(1, 1, M)

        B, L, N, C = feats.shape
        c_add = feats
        idx = knn(center.permute(0, 2, 1), k=self.gcn_k).unsqueeze(dim=1).repeat_interleave(self.depth, dim=1).reshape(B*L,N,-1)
        c_add = self.cls_route(c_add.reshape(B*L,N,-1), idx).reshape(B, L, N, -1)
        softmax_output = torch.softmax(c_add, dim=-1)
        cls_policy = torch.nn.functional.one_hot(torch.argmax(softmax_output.detach(), dim=-1), num_classes=c_add.shape[-1]).float()
        c_add = self.cls_emb(softmax_output).reshape(B, L, N, -1)
        # 对B*L N C的feats进行排序
        detached_index = torch.argmax(cls_policy, dim=-1, keepdim=False).view(B*L, N)  # [B, HW]
        _, x_sort_indices = torch.sort(detached_index, dim=-1, stable=True)
        x_sort_indices_reverse = self.index_reverse(x_sort_indices)
        feats = self.feature_shuffle(feats.reshape(B*L, N, C), x_sort_indices).reshape(B, L*N, C)  # b, n, c3
        c_add = c_add.reshape(B, L*N, -1)
        feats = self.cls_feat(feats, c_add.permute(0,2,1)).reshape(B*L, N, C)
        feats = self.feature_shuffle(feats, x_sort_indices_reverse).reshape(B, L, N, C)

        feature_list = [feats[:,7],feats[:,15],feats[:,23]]

        feature_list = [self.cls_norm_feats(x).transpose(-1, -2).contiguous() for x in feature_list]

        for i in range(self.seg_depth):
            feature_list[i] = self.cls_propagations[i](pts.transpose(-1, -2), center.transpose(-1, -2), pts.transpose(-1, -2), feature_list[i])

        x = torch.cat((feature_list[0], feature_list[1], feature_list[2]), dim=1)  # 1152
        x_max = torch.max(x,2)[0]
        x_avg = torch.mean(x,2)
        x_max_feature = x_max.view(B, -1).unsqueeze(-1).repeat(1, 1, M)
        x_avg_feature = x_avg.view(B, -1).unsqueeze(-1).repeat(1, 1, M)
        cls_label_one_hot = cls_label.view(B, 16, 1)
        cls_label_feature = self.cls_label_conv(cls_label_one_hot).repeat(1, 1, M)

        x_global_feature = torch.cat((x_max_feature, x_avg_feature, cls_label_feature), 1) #1152*2 + 64

        x = torch.cat((x_global_feature, x), 1)
        x = self.cls_relu(self.cls_bns1(self.cls_convs1(x)))
        x = self.cls_dp1(x)
        x = self.cls_relu(self.cls_bns2(self.cls_convs2(x)))
        x = self.cls_relu(self.cls_bns3(self.cls_convs3(x)))
        x = self.cls_convs4(x)
        x = F.log_softmax(x, dim=1)
        x = x.permute(0, 2, 1)
        return x

class get_loss(nn.Module):
    def __init__(self):
        super(get_loss, self).__init__()

    def forward(self, pred, target):
        total_loss = F.nll_loss(pred, target)
        return total_loss