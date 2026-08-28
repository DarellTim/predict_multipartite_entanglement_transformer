

import os
import sys
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingLR
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import r2_score
import time
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnn_baselines import GCNPredictor, GATPredictor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
OUTPUT_BASE = "a_results_comment5_gnn"

EPOCHS = 100
BATCH_SIZE = 64
LR = 0.001
HIDDEN_DIM = 32
FEAT_DIM = 10
MAX_NODES = 41
SEEDS = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000]


def load_data(qubit_label, metric):
    if metric == 'Q1':
        graph_folder, label_file, idx = 'Graph_Entanglement', 'list_ent.pkl', 'q1'
    else:
        graph_folder, label_file, idx = 'Graph_Scott2', 'list_scott2.pkl', 'q2'

    def load_one(q):
        folder = f"{BASE_DIR}/qubit-{q}/{graph_folder}"
        with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
            g = pickle.load(f)
        with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
            a = pickle.load(f)
        with open(os.path.join(folder, label_file), 'rb') as f:
            lab = pickle.load(f)
        t = np.array([item[2] for item in lab], dtype=np.float32)
        return g, a, t

    if qubit_label == 'Mix':
        all_g, all_a, all_t, qlabels = [], [], [], []
        for q in ['4', '5', '6']:
            g, a, t = load_one(q)
            all_g.extend(g); all_a.extend(a); all_t.extend(t)
            qlabels.extend([q]*len(g))
        all_t = np.array(all_t, dtype=np.float32)
        qlabels = np.array(qlabels)
        # Stratified split (seed=42, identical to paper)
        rng = np.random.RandomState(42)
        tr, te = [], []
        for q in ['4', '5', '6']:
            idxs = np.where(qlabels == q)[0]
            rng.shuffle(idxs)
            n_tr = int(0.8*len(idxs))
            tr.extend(idxs[:n_tr]); te.extend(idxs[n_tr:])
        return (np.array(all_g, dtype=np.float32), np.array(all_a, dtype=np.float32),
                all_t, np.array(tr), np.array(te))
    else:
        g, a, t = load_one(qubit_label)
        qdir = f"{BASE_DIR}/qubit-{qubit_label}"
        with open(os.path.join(qdir, f"a_train_indices_{idx}.pkl"), 'rb') as f:
            tr = pickle.load(f)
        with open(os.path.join(qdir, f"a_test_indices_{idx}.pkl"), 'rb') as f:
            te = pickle.load(f)
        return (np.array(g, dtype=np.float32), np.array(a, dtype=np.float32),
                t, np.array(tr), np.array(te))


def make_loader(g, a, t, idx, shuffle):
    gg = torch.tensor(g[idx]); aa = torch.tensor(a[idx]); tt = torch.tensor(t[idx])
    return DataLoader(TensorDataset(gg, aa, tt), batch_size=BATCH_SIZE,
                      shuffle=shuffle, num_workers=0)


def set_seed(s):
    torch.manual_seed(s); torch.cuda.manual_seed_all(s); np.random.seed(s)
    import random; random.seed(s)
    torch.backends.cudnn.deterministic = True


def build_model(model_name):
    if model_name == 'GCN':
        return GCNPredictor(feat_dim=FEAT_DIM, hidden_dim=HIDDEN_DIM, max_nodes=MAX_NODES)
    elif model_name == 'GAT':
        return GATPredictor(feat_dim=FEAT_DIM, hidden_dim=HIDDEN_DIM, n_heads=2, max_nodes=MAX_NODES)
    raise ValueError(model_name)


def train_eval(model_name, seed, tr_loader, te_loader):
    set_seed(seed)
    model = build_model(model_name).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.MSELoss()

    for epoch in range(EPOCHS):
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
    rho = float(spearmanr(Y, P)[0]); tau = float(kendalltau(Y, P)[0])
    r2 = float(r2_score(Y, P))
    return rmse, rho, tau, r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['GCN', 'GAT'])
    ap.add_argument('--metric', required=True, choices=['Q1', 'Q2'])
    ap.add_argument('--qubit', required=True, choices=['4', '5', '6', 'Mix'])
    ap.add_argument('--seeds', type=str, default=None)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(',')] if args.seeds else SEEDS

    out_dir = os.path.join(OUTPUT_BASE, args.model, args.metric)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {args.model} — {args.metric} on {args.qubit}-qubit")
    print(f"  Seeds: {seeds}, Device: {DEVICE}")
    print(f"{'='*60}")

    g, a, t, tr, te = load_data(args.qubit, args.metric)
    print(f"  Train: {len(tr)}, Test: {len(te)}")
    tr_loader = make_loader(g, a, t, tr, True)
    te_loader = make_loader(g, a, t, te, False)

    rows = []
    for seed in seeds:
        t0 = time.time()
        rmse, rho, tau, r2 = train_eval(args.model, seed, tr_loader, te_loader)
        dt = time.time()-t0
        print(f"  seed {seed}: RMSE={rmse:.5f} rho={rho:.4f} tau={tau:.4f} R2={r2:.4f} ({dt:.0f}s)")
        rows.append({'model': args.model, 'metric': args.metric, 'qubit': args.qubit,
                     'seed': seed, 'rmse': rmse, 'rho': rho, 'tau': tau, 'r2': r2})

    log_path = os.path.join(out_dir, f"{args.qubit}_log.csv")
    with open(log_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    rmses = [r['rmse'] for r in rows]
    print(f"\n  {args.model} {args.metric} {args.qubit}: "
          f"RMSE = {np.mean(rmses):.5f} ± {np.std(rmses, ddof=1):.5f}")
    print(f"  Saved: {log_path}")


if __name__ == '__main__':
    main()