
import os
import sys
import pickle
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

# Import audit-aligned model
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_transformer import TransformerPredictor

# KONFIGURASI

QUBIT = 6
SAMPLE_SIZES = [500, 1000, 3000, 5000, 8000]
SEEDS = [0, 1000, 2000]  # 3 seeds per N

# Hyperparameters (audit-aligned)
EPOCHS = 100
BATCH_SIZE = 64
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Test split
TEST_RATIO = 0.2
SPLIT_SEED = 42  

METRICS = {
    'MW': {
        'graph_folder': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Entanglement',
        'label_file': 'list_ent.pkl',
        'display': 'Meyer-Wallach',
        'short': 'mw'
    },
    'Scott2': {
        'graph_folder': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Scott2',
        'label_file': 'list_scott2.pkl',
        'display': 'Scott Order-2',
        'short': 'scott2'
    },
    'Scott3': {
        'graph_folder': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Scott3',
        'label_file': 'list_scott3.pkl',
        'display': 'Scott Order-3',
        'short': 'scott3'
    },
    'Scott4': {
        'graph_folder': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Scott4',
        'label_file': 'list_scott4.pkl',
        'display': 'Scott Order-4',
        'short': 'scott4'
    }
}

# UTILITIES

class ModelArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = True
    dropratio = 0.1


class EvalModelArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = False
    dropratio = 0.0


class CircuitDataset(Dataset):
    def __init__(self, indices, graph_list, adj_list, target_list):
        self.indices = indices
        self.graph_list = graph_list
        self.adj_list = adj_list
        self.target_list = target_list
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        ops = torch.tensor(self.graph_list[real_idx], dtype=torch.float32)
        adj = torch.tensor(self.adj_list[real_idx], dtype=torch.float32)
        target = torch.tensor(self.target_list[real_idx], dtype=torch.float32)
        return ops, adj, target


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_dataset(metric_info):
    folder = metric_info['graph_folder']
    
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    with open(os.path.join(folder, metric_info['label_file']), 'rb') as f:
        labels_raw = pickle.load(f)
    
    # Extract target column [2]
    targets = np.array([item[2] for item in labels_raw], dtype=np.float32)
    
    return graphs, adjs, targets


def get_train_test_indices(total_len):
    rng = np.random.default_rng(SPLIT_SEED)
    indices = np.arange(total_len)
    rng.shuffle(indices)
    
    n_test = int(np.floor(TEST_RATIO * total_len))
    test_idx = indices[:n_test]
    train_pool_idx = indices[n_test:]
    
    return train_pool_idx, test_idx

# TRAIN & EVAL

def train_one_run(graphs, adjs, targets, train_idx, test_idx, seed, metric_name, N):
    """Train satu model dengan training subset, return RMSE di test set"""
    setup_seed(seed)
    
    train_ds = CircuitDataset(train_idx, graphs, adjs, targets)
    test_ds = CircuitDataset(test_idx, graphs, adjs, targets)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, pin_memory=True)
    
    model = TransformerPredictor(ModelArgs()).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    # Training 
    for epoch in range(EPOCHS):
        model.train()
        for batch_ops, batch_adj, batch_target in train_loader:
            batch_ops = batch_ops.to(DEVICE)
            batch_adj = batch_adj.to(DEVICE)
            batch_target = batch_target.to(DEVICE)
            
            optimizer.zero_grad()
            pred = model(batch_ops, batch_adj)
            loss = criterion(pred, batch_target)
            loss.backward()
            optimizer.step()
        scheduler.step()
    
    # Evaluation
    model.eval()
    test_targets, test_preds = [], []
    with torch.no_grad():
        for batch_ops, batch_adj, batch_target in test_loader:
            batch_ops = batch_ops.to(DEVICE)
            batch_adj = batch_adj.to(DEVICE)
            pred = model(batch_ops, batch_adj).cpu().numpy()
            test_preds.extend(pred)
            test_targets.extend(batch_target.numpy())
    
    rmse = np.sqrt(mean_squared_error(test_targets, test_preds))
    return rmse


def run_metric_experiment(metric_name, metric_info):
    """Run full experiment untuk satu metric: 5 N × 3 seed = 15 runs"""
    print(f"\n{'='*70}")
    print(f" METRIC: {metric_name} ({metric_info['display']})")
    print(f"{'='*70}")
    
    # Load data
    graphs, adjs, targets = load_dataset(metric_info)
    print(f"   Total circuits: {len(graphs)}")
    print(f"   Target range: [{targets.min():.4f}, {targets.max():.4f}]")
    
    train_pool_idx, test_idx = get_train_test_indices(len(graphs))
    print(f"   Train pool: {len(train_pool_idx)}, Test: {len(test_idx)}")
    
    results = {}  # {N: [rmse_seed1, rmse_seed2, rmse_seed3]}
    
    for N in SAMPLE_SIZES:
        if N > len(train_pool_idx):
            print(f"  N={N} > train pool ({len(train_pool_idx)}), skip")
            continue
        
        results[N] = []
        for seed in SEEDS:
            print(f"\n  N={N}, seed={seed}", end='', flush=True)
            t_start = time.time()
            
            # Subsample training set dengan seed
            rng = np.random.default_rng(seed=seed)
            sub_idx = rng.choice(train_pool_idx, size=N, replace=False)
            
            rmse = train_one_run(
                graphs, adjs, targets,
                sub_idx, test_idx, seed, metric_name, N
            )
            
            elapsed = time.time() - t_start
            results[N].append(rmse)
            print(f" → RMSE={rmse:.5f} ({elapsed:.1f}s)")
        
        mean_rmse = np.mean(results[N])
        std_rmse = np.std(results[N])
        print(f" N={N}: RMSE = {mean_rmse:.5f} ± {std_rmse:.5f}")
    
    return results

# PLOTTING

def setup_paper_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.2,
        'ytick.major.width': 1.2,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
    })
    sns.set_theme(style="ticks", context="paper", font_scale=1.3)


def plot_combined(all_results, output_dir):
    """Plot 4 metrics dalam 1 figure untuk paper"""
    setup_paper_style()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    colors = {'MW': '#D62728', 'Scott2': '#1F77B4',
              'Scott3': '#2CA02C', 'Scott4': '#D4AF37'}
    markers = {'MW': 'o', 'Scott2': 's', 'Scott3': '^', 'Scott4': 'D'}
    
    for metric_name, results in all_results.items():
        if not results:
            continue
        
        ns = sorted(results.keys())
        means = [np.mean(results[n]) for n in ns]
        stds = [np.std(results[n]) for n in ns]
        
        ax.errorbar(ns, means, yerr=stds,
                    marker=markers[metric_name], markersize=8,
                    color=colors[metric_name], linewidth=2,
                    capsize=4, capthick=1.5,
                    label=METRICS[metric_name]['display'])
    
    ax.set_xlabel('Sampling size $N$', fontsize=14, fontweight='bold')
    ax.set_ylabel('RMSE on test set', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(frameon=False, fontsize=12, loc='upper right')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_title(f'RMSE Convergence with Sampling Size (Qubit-{QUBIT})',
                 fontsize=14, fontweight='bold', pad=15)
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'A2_rmse_vs_sampling_size.png')
    plt.savefig(output_file, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"\n Combined plot saved: {output_file}")


def save_results_csv(all_results, output_dir):
    """Save raw results untuk paper table"""
    import csv
    csv_path = os.path.join(output_dir, 'A2_rmse_results.csv')
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'N', 'seed', 'rmse', 'mean', 'std'])
        
        for metric_name, results in all_results.items():
            for N, rmses in sorted(results.items()):
                mean = np.mean(rmses)
                std = np.std(rmses)
                for seed, rmse in zip(SEEDS, rmses):
                    writer.writerow([metric_name, N, seed, rmse, mean, std])
    
    print(f" Results saved: {csv_path}")


# MAIN

def main():
    print(" Figure A2: RMSE vs Sampling Size")
    print(f"   Device: {DEVICE}")
    print(f"   Qubit: {QUBIT}")
    print(f"   Sample sizes: {SAMPLE_SIZES}")
    print(f"   Seeds: {SEEDS}")
    print(f"   Total runs: {len(SAMPLE_SIZES) * len(SEEDS) * len(METRICS)}")
    print(f"   Estimated time: ~10-15 hours")
    print()
    
    output_dir = "figures_appendix"
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = {}
    
    for metric_name, metric_info in METRICS.items():
        
        try:
            results = run_metric_experiment(metric_name, metric_info)
            all_results[metric_name] = results
        except Exception as e:
            print(f" Error pada {metric_name}: {e}")
            continue
    
    # Plot & save
    if all_results:
        save_results_csv(all_results, output_dir)
        plot_combined(all_results, output_dir)
    
    print(f"\n selesai {output_dir}/")
    print("\n Interpretasi:")


if __name__ == '__main__':
    main()