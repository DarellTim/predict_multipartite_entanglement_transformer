

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_adj(adj):
    """Symmetric normalization: D^-1/2 (A + I) D^-1/2. adj: (B, M, M)."""
    B, M, _ = adj.shape
    # Symmetrize (GNNs operate on undirected connectivity)
    adj = adj + adj.transpose(-1, -2)
    adj = torch.clamp(adj, max=1.0)
    # Add self-loops
    eye = torch.eye(M, device=adj.device).unsqueeze(0).expand(B, -1, -1)
    adj = adj + eye
    # Degree
    deg = adj.sum(dim=-1)  # (B, M)
    dinv_sqrt = torch.pow(deg.clamp(min=1e-6), -0.5)
    Dinv = torch.diag_embed(dinv_sqrt)  # (B, M, M)
    return Dinv @ adj @ Dinv


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj_norm):
        # x: (B, M, in), adj_norm: (B, M, M)
        support = self.linear(x)
        return torch.bmm(adj_norm, support)


class GCNPredictor(nn.Module):
    """2-layer GCN, mean-pool, MLP head, sigmoid output."""
    def __init__(self, feat_dim=10, hidden_dim=32, max_nodes=41):
        super().__init__()
        self.gc1 = GCNLayer(feat_dim, hidden_dim)
        self.gc2 = GCNLayer(hidden_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x, adj):
        x = x.float(); adj = adj.float()
        adj_norm = normalize_adj(adj)
        h = F.relu(self.gc1(x, adj_norm))
        h = F.relu(self.gc2(h, adj_norm))
        # Mean-pool over nodes that have any feature (real nodes)
        node_mask = (x.abs().sum(dim=-1) > 0).float().unsqueeze(-1)  # (B,M,1)
        h_sum = (h * node_mask).sum(dim=1)
        n_real = node_mask.sum(dim=1).clamp(min=1.0)
        h_pool = h_sum / n_real
        out = F.leaky_relu(self.fc1(h_pool), 0.01)
        out = self.fc2(out).view(-1)
        return torch.sigmoid(out)


class GATLayer(nn.Module):
    """Single-head graph attention layer (Velickovic et al.)."""
    def __init__(self, in_dim, out_dim, n_heads=2, concat=True):
        super().__init__()
        self.n_heads = n_heads
        self.concat = concat
        self.out_dim = out_dim
        self.W = nn.Linear(in_dim, out_dim * n_heads, bias=False)
        self.a_src = nn.Parameter(torch.zeros(1, n_heads, out_dim))
        self.a_dst = nn.Parameter(torch.zeros(1, n_heads, out_dim))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.leaky = nn.LeakyReLU(0.2)

    def forward(self, x, adj):
        B, M, _ = x.shape
        H = self.W(x).view(B, M, self.n_heads, self.out_dim)  # (B,M,nh,d)
        # Attention scores
        src = (H * self.a_src.unsqueeze(0)).sum(-1)  # (B,M,nh)
        dst = (H * self.a_dst.unsqueeze(0)).sum(-1)  # (B,M,nh)
        # e[b,i,j,h] = src[b,i,h] + dst[b,j,h]
        e = src.unsqueeze(2) + dst.unsqueeze(1)  # (B,M,M,nh)
        e = self.leaky(e)
        # Mask by adjacency (symmetrized + self loops)
        a = adj + adj.transpose(-1, -2)
        a = torch.clamp(a, max=1.0)
        eye = torch.eye(M, device=x.device).unsqueeze(0).expand(B, -1, -1)
        a = torch.clamp(a + eye, max=1.0)  # (B,M,M)
        mask = a.unsqueeze(-1)  # (B,M,M,1)
        e = e.masked_fill(mask == 0, float('-inf'))
        alpha = torch.softmax(e, dim=2)  # over j
        alpha = torch.nan_to_num(alpha, 0.0)
        # Aggregate: out[b,i,h,d] = sum_j alpha[b,i,j,h] * H[b,j,h,d]
        out = torch.einsum('bijh,bjhd->bihd', alpha, H)  # (B,M,nh,d)
        if self.concat:
            return out.reshape(B, M, self.n_heads * self.out_dim)
        else:
            return out.mean(dim=2)  # (B,M,d)


class GATPredictor(nn.Module):
    """2-layer GAT, mean-pool, MLP head, sigmoid output."""
    def __init__(self, feat_dim=10, hidden_dim=32, n_heads=2, max_nodes=41):
        super().__init__()
        # Layer1: multi-head concat -> hidden_dim total
        per_head = hidden_dim // n_heads
        self.gat1 = GATLayer(feat_dim, per_head, n_heads=n_heads, concat=True)
        # Layer2: average heads -> hidden_dim
        self.gat2 = GATLayer(per_head * n_heads, hidden_dim, n_heads=n_heads, concat=False)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x, adj):
        x = x.float(); adj = adj.float()
        h = F.elu(self.gat1(x, adj))
        h = F.elu(self.gat2(h, adj))
        node_mask = (x.abs().sum(dim=-1) > 0).float().unsqueeze(-1)
        h_sum = (h * node_mask).sum(dim=1)
        n_real = node_mask.sum(dim=1).clamp(min=1.0)
        h_pool = h_sum / n_real
        out = F.leaky_relu(self.fc1(h_pool), 0.01)
        out = self.fc2(out).view(-1)
        return torch.sigmoid(out)