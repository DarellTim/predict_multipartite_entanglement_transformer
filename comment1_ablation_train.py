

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
from ablation_model import AblationTransformerPredictor



DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
OUTPUT_BASE = "a_results_ablation_dag"

VARIANTS = ['directed', 'undirected', 'none']

# Training hyperparameters (match paper protocol)
EPOCHS = 100
BATCH_SIZE = 64
LR = 0.001
HIDDEN_DIM = 32
NHEAD = 2
NUM_LAYERS = 2


class ModelArgs:
    hidden_dim = HIDDEN_DIM
    nhead = NHEAD
    num_layers = NUM_LAYERS
    dropout = False
    dropratio = 0.0


def load_dataset(qubit_label, metric):
    """Load graphs, adjacencies, targets, train/test indices"""
    if metric == 'Q1':
        graph_folder = 'Graph_Entanglement'
        label_file = 'list_ent.pkl'
        idx_suffix = 'q1'
    elif metric == 'Q2':
        graph_folder = 'Graph_Scott2'
        label_file = 'list_scott2.pkl'
        idx_suffix = 'q2'
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    folder = f"{BASE_DIR}/qubit-{qubit_label}/{graph_folder}"
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    with open(os.path.join(folder, label_file), 'rb') as f:
        labels_raw = pickle.load(f)
    
    targets = np.array([item[2] for item in labels_raw], dtype=np.float32)
    
    qubit_dir = f"{BASE_DIR}/qubit-{qubit_label}"
    with open(os.path.join(qubit_dir, f"a_train_indices_{idx_suffix}.pkl"), 'rb') as f:
        train_idx = pickle.load(f)
    with open(os.path.join(qubit_dir, f"a_test_indices_{idx_suffix}.pkl"), 'rb') as f:
        test_idx = pickle.load(f)
    
    # Convert to tensors
    graphs = np.array(graphs, dtype=np.float32)
    adjs = np.array(adjs, dtype=np.float32)
    
    return graphs, adjs, targets, train_idx, test_idx


def make_loader(graphs, adjs, targets, indices, batch_size, shuffle):
    g = torch.tensor(graphs[indices])
    a = torch.tensor(adjs[indices])
    y = torch.tensor(targets[indices])
    ds = TensorDataset(g, a, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


# =======================
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_config(variant, seed, train_loader, test_loader, save_path):
    """Train one (variant, seed) combination, return final test RMSE."""
    set_seed(seed)
    
    model = AblationTransformerPredictor(
        ModelArgs(), encoding_variant=variant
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
    
    # Save final-epoch model (no validation-based selection per paper protocol)
    torch.save(model.state_dict(), save_path)
    
    # Evaluate
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for g, a, y in test_loader:
            g, a = g.to(DEVICE), a.to(DEVICE)
            pred = model(g, a).cpu().numpy()
            all_preds.append(pred)
            all_targets.append(y.numpy())
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    rmse = np.sqrt(np.mean((preds - targets) ** 2))
    
    return rmse, preds, targets


# ============
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metric', type=str, required=True, choices=['Q1', 'Q2'])
    parser.add_argument('--qubit', type=str, required=True,
                        choices=['4', '5', '6', 'Mix'])
    parser.add_argument('--n_seeds', type=int, default=3,
                        help='Number of seeds per variant (default: 3)')
    parser.add_argument('--seeds', type=str, default=None,
                        help='Comma-separated seed list (overrides --n_seeds)')
    args = parser.parse_args()
    
    # Determine seeds to use
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(',')]
    else:
        # Default seeds: 0, 1000, 2000 (subset of full 10-seed protocol)
        seeds = [0, 1000, 2000][:args.n_seeds]
    
    # Setup output dir
    output_dir = os.path.join(OUTPUT_BASE, args.metric, f"qubit-{args.qubit}")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"  Ablation Training — {args.metric} on {args.qubit}-qubit")
    print(f"  Variants: {VARIANTS}")
    print(f"  Seeds:    {seeds}")
    print(f"  Device:   {DEVICE}")
    print(f"  Output:   {output_dir}")
    print(f"{'='*70}\n")
    
    # Load data once
    print("Loading data...")
    graphs, adjs, targets, train_idx, test_idx = load_dataset(args.qubit, args.metric)
    train_loader = make_loader(graphs, adjs, targets, train_idx, BATCH_SIZE, True)
    test_loader = make_loader(graphs, adjs, targets, test_idx, BATCH_SIZE, False)
    print(f"  Train size: {len(train_idx)}, Test size: {len(test_idx)}\n")
    
    # Training log
    log_path = os.path.join(output_dir, 'training_log.csv')
    log_rows = []
    
    total_runs = len(VARIANTS) * len(seeds)
    run_idx = 0
    overall_start = time.time()
    
    for variant in VARIANTS:
        for seed in seeds:
            run_idx += 1
            print(f"[{run_idx}/{total_runs}] Variant={variant}, Seed={seed}")
            
            t0 = time.time()
            save_path = os.path.join(output_dir, f"{variant}_seed{seed}.pth")
            rmse, preds, true_y = train_one_config(
                variant, seed, train_loader, test_loader, save_path
            )
            dt = time.time() - t0
            
            print(f"    RMSE = {rmse:.5f}  ({dt:.0f}s)")
            
            # Compute additional metrics
            from scipy.stats import spearmanr, kendalltau
            from sklearn.metrics import r2_score
            rho, _ = spearmanr(true_y, preds)
            tau, _ = kendalltau(true_y, preds)
            r2 = r2_score(true_y, preds)
            
            log_rows.append({
                'variant': variant,
                'seed': seed,
                'rmse': rmse,
                'rho': rho,
                'tau': tau,
                'r2': r2,
                'duration_sec': dt,
            })
    
    # Save log
    with open(log_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)
    
    total_time = time.time() - overall_start
    print(f"\nTotal time: {total_time/60:.1f} min")
    print(f"Training log: {log_path}")
    
    # Print summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY — {args.metric} on {args.qubit}-qubit")
    print(f"{'='*70}")
    print(f"{'Variant':<14} {'Mean RMSE':<14} {'Std':<10} {'Δ vs directed':<14}")
    print("-" * 60)
    
    by_variant = {}
    for v in VARIANTS:
        rmses = [r['rmse'] for r in log_rows if r['variant'] == v]
        by_variant[v] = (np.mean(rmses), np.std(rmses, ddof=1) if len(rmses) > 1 else 0.0)
    
    directed_mean = by_variant['directed'][0]
    for v in VARIANTS:
        m, s = by_variant[v]
        delta = m - directed_mean
        delta_str = f"+{delta*1000:.2f} (×10⁻³)" if delta > 0 else f"{delta*1000:.2f} (×10⁻³)"
        print(f"{v:<14} {m:.5f}        ±{s:.5f}  {delta_str}")


if __name__ == '__main__':
    main()