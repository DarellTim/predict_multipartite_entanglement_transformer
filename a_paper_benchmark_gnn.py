

import os, sys, pickle, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from scipy import stats

# ----------------------------- protocol (matches your repo) -----------------------------
EPOCHS = 100
BATCH_SIZE = 64
LR = 0.001
HIDDEN = 32
NHEAD = 2
NLAYERS = 2
DROPRATIO = 0.1
BASE_DIR = "GeneratedCircuits"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------- data -----------------------------
def load_data(metric, qubit):
    if metric == "Q1":
        folder = f"{BASE_DIR}/qubit-{qubit}/Graph_Entanglement"
        label_file = "list_ent.pkl"
        tr_idx = f"{BASE_DIR}/qubit-{qubit}/a_train_indices_q1.pkl"
        te_idx = f"{BASE_DIR}/qubit-{qubit}/a_test_indices_q1.pkl"
    else:  # Q2
        folder = f"{BASE_DIR}/qubit-{qubit}/Graph_Scott2"
        label_file = "list_scott2.pkl"
        tr_idx = f"{BASE_DIR}/qubit-{qubit}/a_train_indices_q2.pkl"
        te_idx = f"{BASE_DIR}/qubit-{qubit}/a_test_indices_q2.pkl"

    with open(os.path.join(folder, "list_graph.pkl"), "rb") as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, "list_adj.pkl"), "rb") as f:
        adjs = pickle.load(f)
    with open(os.path.join(folder, label_file), "rb") as f:
        labels_raw = pickle.load(f)

    # target = row[2]  (qubit, gate_num, value).  <-- adjust here if your Q2 differs
    targets = np.array([item[2] for item in labels_raw], dtype=np.float32)

    with open(tr_idx, "rb") as f:
        train_idx = pickle.load(f)
    with open(te_idx, "rb") as f:
        test_idx = pickle.load(f)
    return graphs, adjs, targets, train_idx, test_idx


class CircuitDataset(Dataset):
    def __init__(self, indices, graphs, adjs, targets):
        self.indices = list(indices)
        self.graphs, self.adjs, self.targets = graphs, adjs, targets

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        return (torch.tensor(self.graphs[j], dtype=torch.float32),
                torch.tensor(self.adjs[j], dtype=torch.float32),
                torch.tensor(self.targets[j], dtype=torch.float32))


# ----------------------------- backbones -----------------------------
class TransformerBackbone(nn.Module):
    """Mirrors paper_model_transformer.py: vanilla encoder, no padding mask."""
    def __init__(self, h, heads, layers):
        super().__init__()
        enc = nn.TransformerEncoderLayer(d_model=h, nhead=heads, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)

    def forward(self, x, adj, mask):
        return self.enc(x)


def _sym_adj_with_self_loops(adj, mask):
    A = ((adj + adj.transpose(1, 2)) > 0).float()      # symmetrize directed DAG
    eye = torch.eye(A.size(1), device=A.device).unsqueeze(0)
    A = ((A + eye) > 0).float()                          # add self-loops
    m = mask.float()
    A = A * m.unsqueeze(1) * m.unsqueeze(2)              # drop padded rows/cols
    A = ((A + eye * m.unsqueeze(2)) > 0).float()         # keep self-loop on valid nodes
    return A


class GCNBackbone(nn.Module):
    def __init__(self, h, layers):
        super().__init__()
        self.lins = nn.ModuleList([nn.Linear(h, h) for _ in range(layers)])

    def forward(self, x, adj, mask):
        A = _sym_adj_with_self_loops(adj, mask)
        deg = A.sum(-1, keepdim=True).clamp(min=1.0)
        dinv = deg.pow(-0.5)
        A_norm = dinv * A * dinv.transpose(1, 2)         # D^-1/2 A D^-1/2
        h = x
        for lin in self.lins:
            h = F.relu(lin(torch.bmm(A_norm, h)))
        return h


class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads):
        super().__init__()
        assert out_dim % heads == 0
        self.heads, self.hd = heads, out_dim // heads
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.hd))
        self.a_dst = nn.Parameter(torch.empty(heads, self.hd))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.leaky = nn.LeakyReLU(0.2)

    def forward(self, h, A_mask):
        B, N, _ = h.shape
        Wh = self.W(h).view(B, N, self.heads, self.hd).permute(0, 2, 1, 3)   # [B,heads,N,hd]
        s = (Wh * self.a_src.view(1, self.heads, 1, self.hd)).sum(-1)        # [B,heads,N]
        d = (Wh * self.a_dst.view(1, self.heads, 1, self.hd)).sum(-1)
        e = self.leaky(s.unsqueeze(-1) + d.unsqueeze(-2))                    # [B,heads,N,N]
        e = e.masked_fill(A_mask.unsqueeze(1) == 0, float("-inf"))
        alpha = torch.nan_to_num(torch.softmax(e, dim=-1))
        out = torch.matmul(alpha, Wh).permute(0, 2, 1, 3).reshape(B, N, self.heads * self.hd)
        return out


class GATBackbone(nn.Module):
    def __init__(self, h, layers, heads):
        super().__init__()
        self.layers = nn.ModuleList([GATLayer(h, h, heads) for _ in range(layers)])

    def forward(self, x, adj, mask):
        A = _sym_adj_with_self_loops(adj, mask)
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, A)
            if i < len(self.layers) - 1:
                h = F.elu(h)
        return h


# ----------------------------- readout heads -----------------------------
class FlattenHead(nn.Module):
    """Exactly the paper's head."""
    def __init__(self, h, n):
        super().__init__()
        self.fc1 = nn.Linear(h, 1)
        self.drop = nn.Dropout(DROPRATIO)
        self.fc2 = nn.Linear(n, 1)

    def forward(self, h, mask):
        out = self.drop(self.fc1(h)).view(h.size(0), -1)
        out = F.leaky_relu(out, 0.01)
        return torch.sigmoid(self.fc2(out).view(-1))


class MeanHead(nn.Module):
    """Standard permutation-invariant graph readout."""
    def __init__(self, h, n):
        super().__init__()
        self.fc = nn.Linear(h, 1)

    def forward(self, h, mask):
        m = mask.float().unsqueeze(-1)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return torch.sigmoid(self.fc(pooled).view(-1))


# ----------------------------- full model -----------------------------
class Net(nn.Module):
    def __init__(self, backbone_name, readout_name, n_nodes, f_in):
        super().__init__()
        # identical input embedding for ALL models (gate features + adjacency-row topology)
        self.embed_gate = nn.Linear(f_in, HIDDEN, bias=False)
        self.embed_pos = nn.Linear(n_nodes, HIDDEN)
        if backbone_name == "tf":
            self.backbone = TransformerBackbone(HIDDEN, NHEAD, NLAYERS)
        elif backbone_name == "gcn":
            self.backbone = GCNBackbone(HIDDEN, NLAYERS)
        elif backbone_name == "gat":
            self.backbone = GATBackbone(HIDDEN, NLAYERS, NHEAD)
        else:
            raise ValueError(backbone_name)
        self.head = FlattenHead(HIDDEN, n_nodes) if readout_name == "flatten" else MeanHead(HIDDEN, n_nodes)

    def forward(self, ops, adj):
        mask = (ops.abs().sum(-1) > 0)                  # valid (non-padding) nodes
        x = self.embed_gate(ops) + self.embed_pos(adj)
        x = self.backbone(x, adj, mask)
        return self.head(x, mask)


# ----------------------------- train / eval -----------------------------
def rmse_on(model, loader):
    model.eval()
    se, n = 0.0, 0
    with torch.no_grad():
        for ops, adj, y in loader:
            ops, adj, y = ops.to(DEVICE), adj.to(DEVICE), y.to(DEVICE)
            p = model(ops, adj)
            se += ((p - y) ** 2).sum().item()
            n += y.numel()
    return (se / n) ** 0.5


def run_one(backbone, readout, seed, data, n_nodes, f_in):
    graphs, adjs, targets, tr, te = data
    setup_seed(seed)
    tl = DataLoader(CircuitDataset(tr, graphs, adjs, targets), batch_size=BATCH_SIZE, shuffle=True)
    vl = DataLoader(CircuitDataset(te, graphs, adjs, targets), batch_size=BATCH_SIZE)
    model = Net(backbone, readout, n_nodes, f_in).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit = nn.MSELoss()
    for _ in range(EPOCHS):
        model.train()
        for ops, adj, y in tl:
            ops, adj, y = ops.to(DEVICE), adj.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            crit(model(ops, adj), y).backward()
            opt.step()
        sched.step()
    return rmse_on(model, vl)   # final-epoch RMSE, no selection


def cohen_d_paired(a, b):
    diff = np.array(a) - np.array(b)
    sd = diff.std(ddof=1)
    return 0.0 if sd == 0 else diff.mean() / sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=["Q1", "Q2"], required=True)
    ap.add_argument("--qubit", default="Mix", choices=["4", "5", "6", "Mix"])
    ap.add_argument("--n_seeds", type=int, default=10)
    args = ap.parse_args()

    seeds = list(range(0, 10000, 1000))[:args.n_seeds]
    data = load_data(args.metric, args.qubit)
    n_nodes = np.asarray(data[0][0]).shape[0]
    f_in = np.asarray(data[0][0]).shape[1]
    print(f"[{args.metric} | qubit-{args.qubit}] nodes={n_nodes} feat={f_in} "
          f"train={len(data[3])} test={len(data[4])} device={DEVICE}")

    combos = [(b, r) for r in ("flatten", "mean") for b in ("tf", "gcn", "gat")]
    results = {}
    for b, r in combos:
        rmses = []
        for s in seeds:
            rmses.append(run_one(b, r, s, data, n_nodes, f_in))
        results[(b, r)] = np.array(rmses)
        print(f"  {b:3s} | {r:7s} : RMSE {results[(b,r)].mean():.4f} ± {results[(b,r)].std():.4f}")

    def compare(tf_key, gnn_key, gnn_name):
        a, b = results[tf_key], results[gnn_key]
        t, p = stats.ttest_rel(a, b)               # paired across seeds
        d = cohen_d_paired(b, a)                    # >0 means GNN worse than TF
        wins = int((a < b).sum())
        pct = 100 * (b.mean() - a.mean()) / a.mean()
        print(f"  TF{tf_key[1]:>8} vs {gnn_name:3s}{gnn_key[1]:>8} : "
              f"{pct:+5.1f}% (GNN worse) | p={p:.2e} | d={d:.2f} | TF wins {wins}/{len(a)}")

    print("\n=== FAIR best-vs-best  (Transformer-flatten vs GNN-mean) ===")
    compare(("tf", "flatten"), ("gcn", "mean"), "GCN")
    compare(("tf", "flatten"), ("gat", "mean"), "GAT")

    print("\n=== all-flatten  (your current Table 7 setup) ===")
    compare(("tf", "flatten"), ("gcn", "flatten"), "GCN")
    compare(("tf", "flatten"), ("gat", "flatten"), "GAT")

    print("\n=== all-mean  (neutral common readout) ===")
    compare(("tf", "mean"), ("gcn", "mean"), "GCN")
    compare(("tf", "mean"), ("gat", "mean"), "GAT")

    out = f"benchmark_{args.metric}_{args.qubit}.pkl"
    with open(out, "wb") as f:
        pickle.dump({k: v for k, v in results.items()}, f)
    print(f"\nSaved raw per-seed RMSE -> {out}")


if __name__ == "__main__":
    main()