import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from .mamba_pma.modules.mamba_simple import Mamba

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
        a, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        x = x + a
        m = self.mlp(self.ln_2(x))
        x = x + m
        feats.append(self.cls_norm(x.transpose(0, 1)[:,2:]).unsqueeze(1))
        return x


class GPT_extractor(nn.Module):
    def __init__(
        self, embed_dim, num_heads, num_layers, num_classes, trans_dim, group_size, num_group, downrate, gcn_k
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
        # prediction head
        self.increase_dim = nn.Sequential(
            nn.Conv1d(self.trans_dim, 3*(self.group_size), 1)
        )


        self.cls_head_finetune = nn.Sequential(
            nn.Linear(self.trans_dim * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

        self.cls_norm = nn.LayerNorm(self.trans_dim)

    def feature_shuffle(self, x, index):
        dim = index.dim()
        assert x.shape[:dim] == index.shape, "x ({:}) and index ({:}) shape incompatible".format(x.shape, index.shape)

        for _ in range(x.dim() - index.dim()):
            index = index.unsqueeze(-1)
        index = index.expand(x.shape)

        shuffled_x = torch.gather(x, dim=dim - 1, index=index)
        return shuffled_x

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
        cls_token = h[:,1] 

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
        feats = self.feature_shuffle(feats.reshape(B*L, N, C), x_sort_indices).reshape(B, L*N, C)  # b, n, c3
        c_add = c_add.reshape(B, L*N, -1)

        feats = self.cls_feat(feats, c_add.permute(0,2,1))
        feats_last = feats[:,-N:]
        feats_pre = feats[:,:-N]

        concat_f = torch.cat([cls_token, feats_last.max(1)[0], feats_pre.max(1)[0] + feats_pre.mean(1)[0]], dim=-1)
        ret = self.cls_head_finetune(concat_f)
        return ret

