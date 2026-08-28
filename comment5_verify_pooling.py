

import os, sys, pickle, argparse, time, csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingLR
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnn_baselines import GCNLayer, GATLayer, normalize_adj

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
OUTPUT_DIR = "a_results_comment5_verify"

EPOCHS = 100
BATCH_SIZE = 64
LR = 0.001
HIDDEN_DIM = 32
FEAT_DIM = 10
MAX_NODES = 41


# ----- VARIANT 1: GNN with FLATTEN head (like transformer) -----
class GCNFlatten(nn.Module):
    """GCN but with the transformer-style flatten head (no masking)."""
    def __init__(self):
        super().__init__()
        self.gc1 = GCNLayer(FEAT_DIM, HIDDEN_DIM)
        self.gc2 = GCNLayer(HIDDEN_DIM, HIDDEN_DIM)
        self.fc1 = nn.Linear(HIDDEN_DIM, 1)
        self.fc2 = nn.Linear(MAX_NODES, 1)

    def forward(self, x, adj):
        x = x.float(); adj = adj.float()
        adj_norm = normalize_adj(adj)
        h = F.relu(self.gc1(x, adj_norm))
        h = F.relu(self.gc2(h, adj_norm))
        out = self.fc1(h)                # (B, M, 1)
        out = out.view(out.size(0), -1)  # (B, M)
        out = F.leaky_relu(out, 0.01)
        out = self.fc2(out).view(-1)
        return torch.sigmoid(out)


class GATFlatten(nn.Module):
    """GAT but with the transformer-style flatten head (no masking)."""
    def __init__(self):
        super().__init__()
        per_head = HIDDEN_DIM // 2
        self.gat1 = GATLayer(FEAT_DIM, per_head, n_heads=2, concat=True)
        self.gat2 = GATLayer(per_head*2, HIDDEN_DIM, n_heads=2, concat=False)
        self.fc1 = nn.Linear(HIDDEN_DIM, 1)
        self.fc2 = nn.Linear(MAX_NODES, 1)

    def forward(self, x, adj):
        x = x.float(); adj = adj.float()
        h = F.elu(self.gat1(x, adj))
        h = F.elu(self.gat2(h, adj))
        out = self.fc1(h)
        out = out.view(out.size(0), -1)
        out = F.leaky_relu(out, 0.01)
        out = self.fc2(out).view(-1)
        return torch.sigmoid(out)


# ----- VARIANT 2: Transformer with MASKED mean-pool (like GNN) -----
class TransformerMasked(nn.Module):
    """The paper's transformer but with masked mean-pool head (like GNN)."""
    def __init__(self):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=HIDDEN_DIM, nhead=2, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.gate_embedding = nn.Linear(FEAT_DIM, HIDDEN_DIM, bias=False)
        self.positional_mlp = nn.Linear(MAX_NODES, HIDDEN_DIM)
        # Replace fc1+fc2 with a masked-mean head:
        self.head1 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.head2 = nn.Linear(HIDDEN_DIM, 1)

    def forward(self, ops, adj):
        ops = ops.float(); adj = adj.float()
        operational = self.gate_embedding(ops)
        positional = self.positional_mlp(adj)
        h = self.transformer_encoder(operational + positional)  # (B, M, D)
        # Masked mean-pool over real nodes (any nonzero feature)
        node_mask = (ops.abs().sum(dim=-1) > 0).float().unsqueeze(-1)  # (B,M,1)
        h_sum = (h * node_mask).sum(dim=1)
        n_real = node_mask.sum(dim=1).clamp(min=1.0)
        h_pool = h_sum / n_real
        out = F.leaky_relu(self.head1(h_pool), 0.01)
        out = self.head2(out).view(-1)
        return torch.sigmoid(out)


# ----- Data loading (Mix only) -----
def load_mix(metric):
    gf = 'Graph_Entanglement' if metric == 'Q1' else 'Graph_Scott2'
    lf = 'list_ent.pkl' if metric == 'Q1' else 'list_scott2.pkl'

    all_g, all_a, all_t, ql = [], [], [], []
    for q in ['4', '5', '6']:
        folder = f"{BASE_DIR}/qubit-{q}/{gf}"
        with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
            g = pickle.load(f)
        with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
            a = pickle.load(f)
        with open(os.path.join(folder, lf), 'rb') as f:
            lab = pickle.load(f)
        t = [x[2] for x in lab]
        all_g.extend(g); all_a.extend(a); all_t.extend(t); ql.extend([q]*len(g))

    all_t = np.array(all_t, dtype=np.float32)
    ql = np.array(ql)
    rng = np.random.RandomState(42)
    tr, te = [], []
    for q in ['4', '5', '6']:
        idx = np.where(ql == q)[0]
        rng.shuffle(idx)
        n_tr = int(0.8*len(idx))
        tr.extend(idx[:n_tr]); te.extend(idx[n_tr:])
    return (np.array(all_g, dtype=np.float32), np.array(all_a, dtype=np.float32),
            all_t, np.array(tr), np.array(te))


def set_seed(s):
    torch.manual_seed(s); torch.cuda.manual_seed_all(s); np.random.seed(s)
    import random; random.seed(s)
    torch.backends.cudnn.deterministic = True


def train_eval(model, tr_loader, te_loader):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.MSELoss()
    for _ in range(EPOCHS):
        model.train()
        for g, a, y in tr_loader:
            g, a, y = g.to(DEVICE), a.to(DEVICE), y.to(DEVICE)
            pred = model(g, a)
            loss = loss_fn(pred, y)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for g, a, y in te_loader:
            g, a = g.to(DEVICE), a.to(DEVICE)
            P.append(model(g, a).cpu().numpy()); Y.append(y.numpy())
    P = np.concatenate(P); Y = np.concatenate(Y)
    rmse = float(np.sqrt(np.mean((P-Y)**2)))
    return rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metric', required=True, choices=['Q1', 'Q2'])
    ap.add_argument('--seeds', type=str, default='0,1000,2000,3000,4000,5000,6000,7000,8000,9000')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    g, a, t, tr, te = load_mix(args.metric)
    tr_g = torch.tensor(g[tr]); tr_a = torch.tensor(a[tr]); tr_t = torch.tensor(t[tr])
    te_g = torch.tensor(g[te]); te_a = torch.tensor(a[te]); te_t = torch.tensor(t[te])
    tr_loader = DataLoader(TensorDataset(tr_g, tr_a, tr_t), batch_size=BATCH_SIZE, shuffle=True)
    te_loader = DataLoader(TensorDataset(te_g, te_a, te_t), batch_size=BATCH_SIZE, shuffle=False)

    print(f"\n{'='*70}")
    print(f"  POOLING SANITY CHECK — {args.metric} on Mix (seeds {seeds})")
    print(f"{'='*70}")

    variants = {
        'GCN-flatten':       GCNFlatten,
        'GAT-flatten':       GATFlatten,
        'Transformer-masked': TransformerMasked,
    }

    results = {}
    for name, cls in variants.items():
        rmses = []
        for s in seeds:
            set_seed(s)
            model = cls().to(DEVICE)
            t0 = time.time()
            rmse = train_eval(model, tr_loader, te_loader)
            dt = time.time()-t0
            print(f"  {name:<22} seed {s}: RMSE={rmse:.5f} ({dt:.0f}s)")
            rmses.append(rmse)
        m = np.mean(rmses); sd = np.std(rmses, ddof=1) if len(rmses) > 1 else 0
        print(f"  {name:<22} -> {m:.5f} ± {sd:.5f}\n")
        results[name] = (m, sd)

    # Save
    csv_path = os.path.join(OUTPUT_DIR, f"verify_{args.metric}.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['variant', 'rmse_mean', 'rmse_std'])
        for n, (m, sd) in results.items(): w.writerow([n, m, sd])
    print(f"Saved: {csv_path}")

    print(f"\n{'='*70}")
    print(f"  COMPARISON SUMMARY ({args.metric} Mix)")
    print(f"{'='*70}")
    # Reference numbers from previous runs
    if args.metric == 'Q1':
        prev = {'Transformer (orig flatten)': 0.0548, 'GCN (masked-pool)': 0.0543, 'GAT (masked-pool)': 0.0525}
    else:
        prev = {'Transformer (orig flatten)': 0.0505, 'GCN (masked-pool)': 0.0504, 'GAT (masked-pool)': 0.0491}
    print("\n  Original run (inconsistent pooling):")
    for n, v in prev.items(): print(f"    {n:<32} {v:.4f}")
    print("\n  Now (consistent pooling test):")
    for n, (m, sd) in results.items(): print(f"    {n:<32} {m:.4f} ± {sd:.4f}")


if __name__ == '__main__':
    main()