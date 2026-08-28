"""
Train Mix-dataset model with padded architecture (max_nodes=70, feat_dim=12)
for Comment #6 — preparation for 8-qubit zero-shot transfer.

Uses repadded data (must run repad_datasets.py first).

Usage:
  python train_padded_mix.py --metric Q1 --n_seeds 3
  python train_padded_mix.py --metric Q2 --n_seeds 3
"""

import os
import sys
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingLR
import time
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from padded_model import PaddedTransformerPredictor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
OUTPUT_BASE = "a_results_padded_mix"

EPOCHS = 100
BATCH_SIZE = 64
LR = 0.001
MAX_NODES = 70
FEAT_DIM = 12

QUBITS = ["4", "5", "6"]


class ModelArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = False
    dropratio = 0.0


def load_qubit_data(qubit_label, metric):
    if metric == 'Q1':
        graph_folder = 'Graph_Entanglement'
        label_file = 'list_ent.pkl'
    else:
        graph_folder = 'Graph_Scott2'
        label_file = 'list_scott2.pkl'
    
    folder = f"{BASE_DIR}/qubit-{qubit_label}/{graph_folder}"
    
    # Use padded versions
    with open(os.path.join(folder, 'list_graph_padded.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj_padded.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    with open(os.path.join(folder, label_file), 'rb') as f:
        labels_raw = pickle.load(f)
    targets = np.array([item[2] for item in labels_raw], dtype=np.float32)
    
    return graphs, adjs, targets


def load_mix_data(metric):
    """Combine 4/5/6-qubit datasets with stratified split (80/20)."""
    all_graphs = []
    all_adjs = []
    all_targets = []
    qubit_labels = []
    
    for q in QUBITS:
        g, a, t = load_qubit_data(q, metric)
        all_graphs.extend(g)
        all_adjs.extend(a)
        all_targets.extend(t)
        qubit_labels.extend([q] * len(g))
    
    all_targets = np.array(all_targets, dtype=np.float32)
    qubit_labels = np.array(qubit_labels)
    
    # Stratified 80/20 split
    rng = np.random.RandomState(42)
    train_idx = []
    test_idx = []
    for q in QUBITS:
        mask = qubit_labels == q
        idx = np.where(mask)[0]
        rng.shuffle(idx)
        n_train = int(0.8 * len(idx))
        train_idx.extend(idx[:n_train])
        test_idx.extend(idx[n_train:])
    
    return (all_graphs, all_adjs, all_targets, 
            np.array(train_idx), np.array(test_idx))


def make_loader(graphs, adjs, targets, indices, batch_size, shuffle):
    g = torch.tensor(np.array([graphs[i] for i in indices]), dtype=torch.float32)
    a = torch.tensor(np.array([adjs[i] for i in indices]), dtype=torch.float32)
    y = torch.tensor(targets[indices], dtype=torch.float32)
    ds = TensorDataset(g, a, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def train_one(seed, train_loader, test_loader, save_path):
    set_seed(seed)
    model = PaddedTransformerPredictor(
        ModelArgs(), max_nodes=MAX_NODES, feat_dim=FEAT_DIM
    ).to(DEVICE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn = nn.MSELoss()
    
    for epoch in range(EPOCHS):
        model.train()
        for g, a, y in train_loader:
            g, a, y = g.to(DEVICE), a.to(DEVICE), y.to(DEVICE)
            pred = model(g, a)
            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    
    torch.save(model.state_dict(), save_path)
    
    model.eval()
    all_preds, all_y = [], []
    with torch.no_grad():
        for g, a, y in test_loader:
            g, a = g.to(DEVICE), a.to(DEVICE)
            pred = model(g, a).cpu().numpy()
            all_preds.append(pred)
            all_y.append(y.numpy())
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_y)
    rmse = np.sqrt(np.mean((preds - targets) ** 2))
    return rmse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metric', type=str, required=True, choices=['Q1', 'Q2'])
    parser.add_argument('--n_seeds', type=int, default=3)
    parser.add_argument('--seeds', type=str, default=None)
    args = parser.parse_args()
    
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(',')]
    else:
        seeds = [0, 1000, 2000][:args.n_seeds]
    
    output_dir = os.path.join(OUTPUT_BASE, args.metric)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"  Training Padded Mix Model — {args.metric}")
    print(f"  Seeds: {seeds}, Device: {DEVICE}")
    print(f"{'='*70}\n")
    
    print("Loading Mix data...")
    graphs, adjs, targets, train_idx, test_idx = load_mix_data(args.metric)
    print(f"  Train: {len(train_idx)}, Test: {len(test_idx)}\n")
    
    train_loader = make_loader(graphs, adjs, targets, train_idx, BATCH_SIZE, True)
    test_loader = make_loader(graphs, adjs, targets, test_idx, BATCH_SIZE, False)
    
    log_rows = []
    for seed in seeds:
        print(f"Training seed {seed}...")
        t0 = time.time()
        save_path = os.path.join(output_dir, f"padded_mix_seed{seed}.pth")
        rmse = train_one(seed, train_loader, test_loader, save_path)
        dt = time.time() - t0
        print(f"  Seed {seed}: RMSE={rmse:.5f} ({dt:.0f}s)")
        log_rows.append({'seed': seed, 'rmse': rmse, 'duration_sec': dt})
    
    log_path = os.path.join(output_dir, 'training_log.csv')
    with open(log_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['seed', 'rmse', 'duration_sec'])
        w.writeheader()
        w.writerows(log_rows)
    
    mean_rmse = np.mean([r['rmse'] for r in log_rows])
    std_rmse = np.std([r['rmse'] for r in log_rows], ddof=1) if len(log_rows) > 1 else 0
    print(f"\n  Final: RMSE = {mean_rmse:.5f} ± {std_rmse:.5f}")


if __name__ == '__main__':
    main()