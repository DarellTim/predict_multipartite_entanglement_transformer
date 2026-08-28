
import os
import sys
import pickle
import random
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_transformer import TransformerPredictor


EPOCHS = 100
BATCH_SIZE = 256  # ↑ from 64 (4× larger, faster iterations)
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
OUTPUT_DIR = "a_results_ablation"

# 8 ARCHITECTURE CONFIGURATIONS
ARCHITECTURES = [
    (1, 1, 16), (1, 2, 16), (1, 1, 32), (1, 2, 32),
    (2, 1, 16), (2, 2, 16), (2, 1, 32), (2, 2, 32),  # last = baseline
]

ALL_SEEDS = list(range(0, 10000, 1000))


class DynamicArgs:
    def __init__(self, layers, heads, dim):
        self.num_layers = layers
        self.nhead = heads
        self.hidden_dim = dim
        self.dropout = True
        self.dropratio = 0.1


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data_to_gpu(qubit_label, metric):
    """Load and pre-process all data, transfer ke GPU sekali saja"""
    if metric == 'Q1':
        folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Entanglement"
        label_file = 'list_ent.pkl'
        metric_idx = 'q1'
    else:
        folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Scott2"
        label_file = 'list_scott2.pkl'
        metric_idx = 'q2'
    
    print(f"   Loading data files...")
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    with open(os.path.join(folder, label_file), 'rb') as f:
        labels_raw = pickle.load(f)
    targets = np.array([item[2] for item in labels_raw], dtype=np.float32)
    
    qubit_dir = f"{BASE_DIR}/qubit-{qubit_label}"
    train_idx_path = os.path.join(qubit_dir, f"a_train_indices_{metric_idx}.pkl")
    test_idx_path = os.path.join(qubit_dir, f"a_test_indices_{metric_idx}.pkl")
    
    if not os.path.exists(train_idx_path):
        print(f" Indices not found. Run a_paper_q1_split_traintest.py first!")
        sys.exit(1)
    
    with open(train_idx_path, 'rb') as f:
        train_idx = pickle.load(f)
    with open(test_idx_path, 'rb') as f:
        test_idx = pickle.load(f)
    
    # Pre-stack ALL data dan transfer ke GPU (sekali saja!)
    print(f" Pre-loading to GPU memory...")
    all_graphs = np.stack([np.array(graphs[i]) for i in range(len(graphs))]).astype(np.float32)
    all_adjs = np.stack([np.array(adjs[i]) for i in range(len(adjs))]).astype(np.float32)
    
    train_graphs = torch.tensor(all_graphs[train_idx]).to(DEVICE)
    train_adjs = torch.tensor(all_adjs[train_idx]).to(DEVICE)
    train_targets = torch.tensor(targets[train_idx]).to(DEVICE)
    
    test_graphs = torch.tensor(all_graphs[test_idx]).to(DEVICE)
    test_adjs = torch.tensor(all_adjs[test_idx]).to(DEVICE)
    test_targets = torch.tensor(targets[test_idx]).to(DEVICE)
    
    print(f" Train: {len(train_idx)}, Test: {len(test_idx)}")
    print(f"  GPU memory pre-loaded ✓")
    
    return {
        'train_graphs': train_graphs,
        'train_adjs': train_adjs,
        'train_targets': train_targets,
        'test_graphs': test_graphs,
        'test_adjs': test_adjs,
        'test_targets': test_targets,
    }


def train_one(arch, seed, gpu_data, use_amp=True):
    """Train single (arch, seed). Returns final-epoch test RMSE."""
    layers, heads, hidden_dim = arch
    setup_seed(seed)
    
 
    train_graphs = gpu_data['train_graphs']
    train_adjs = gpu_data['train_adjs']
    train_targets = gpu_data['train_targets']
    test_graphs = gpu_data['test_graphs']
    test_adjs = gpu_data['test_adjs']
    test_targets = gpu_data['test_targets']
    
    n_train = train_graphs.shape[0]
    n_test = test_graphs.shape[0]
    
    # Model
    args = DynamicArgs(layers, heads, hidden_dim)
    model = TransformerPredictor(args).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.MSELoss()
    
    # AMP setup (if available)
    scaler = GradScaler() if use_amp and DEVICE.type == 'cuda' else None
    
    # Training loop
    for epoch in range(EPOCHS):
        model.train()
        
        # Shuffle indices on each epoch (deterministic per seed)
        perm = torch.randperm(n_train, device=DEVICE)
        
        for batch_start in range(0, n_train, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, n_train)
            batch_idx = perm[batch_start:batch_end]
            
            ops = train_graphs[batch_idx]
            adj = train_adjs[batch_idx]
            target = train_targets[batch_idx]
            
            optimizer.zero_grad()
            
            if scaler is not None:
                with autocast():
                    pred = model(ops, adj)
                    loss = criterion(pred, target)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(ops, adj)
                loss = criterion(pred, target)
                loss.backward()
                optimizer.step()
        
        scheduler.step()
    
    # FINAL EPOCH evaluation only
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for batch_start in range(0, n_test, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, n_test)
            ops = test_graphs[batch_start:batch_end]
            adj = test_adjs[batch_start:batch_end]
            target = test_targets[batch_start:batch_end]
            pred = model(ops, adj)
            test_loss += ((pred - target) ** 2).sum().item()
    test_loss /= n_test
    return float(np.sqrt(test_loss))

def run_ablation(qubit_label, metric, n_seeds, use_amp=True):
    seeds = ALL_SEEDS[:n_seeds]
    
    print(f"\n{'='*70}")
    print(f"⚡ ABLATION (FAST) — Qubit-{qubit_label} {metric}")
    print(f"{'='*70}")
    print(f"   Seeds: {seeds} ({n_seeds} seeds)")
    print(f"   Architectures: {len(ARCHITECTURES)}")
    print(f"   Total runs: {len(ARCHITECTURES) * n_seeds}")
    print(f"   Epochs per run: {EPOCHS}")
    print(f"   Batch size: {BATCH_SIZE} (audit: 64, fast: 256)")
    print(f"   AMP (mixed precision): {'ON' if use_amp else 'OFF'}")
    
    print(f"\n Loading data...")
    gpu_data = load_data_to_gpu(qubit_label, metric)
    
    results = {}
    config_start = time.time()
    
    for arch_idx, arch in enumerate(ARCHITECTURES):
        layers, heads, hidden_dim = arch
        arch_name = f"{layers}-{heads}-{hidden_dim}"
        results[arch_name] = []
        
        is_baseline = (arch == (2, 2, 32))
        marker = " [BASELINE]" if is_baseline else ""
        
        print(f"\n Arch {arch_idx+1}/{len(ARCHITECTURES)}: {arch_name}{marker}")
        
        for seed_idx, seed in enumerate(seeds):
            t_start = time.time()
            rmse = train_one(arch, seed, gpu_data, use_amp=use_amp)
            elapsed = time.time() - t_start
            results[arch_name].append(rmse)
            
            print(f"     Seed {seed:>4d} ({seed_idx+1}/{n_seeds}): "
                  f"RMSE = {rmse:.5f} | {elapsed:.0f}s", flush=True)
        
        rmses = np.array(results[arch_name])
        print(f" {arch_name}: RMSE = {rmses.mean():.5f} ± {rmses.std():.5f}")
    
    config_elapsed = time.time() - config_start
    print(f"\n Config time: {config_elapsed/60:.1f} min")
    
    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = f"{OUTPUT_DIR}/ablation_qubit{qubit_label}_{metric}_n{n_seeds}.pkl"
    
    full_data = {
        'qubit_label': qubit_label,
        'metric': metric,
        'n_seeds': n_seeds,
        'seeds': seeds,
        'epochs': EPOCHS,
        'batch_size': BATCH_SIZE,
        'amp': use_amp,
        'architectures': ARCHITECTURES,
        'results': results,
    }
    with open(save_path, 'wb') as f:
        pickle.dump(full_data, f)
    print(f" Saved: {save_path}")
    
    # Free GPU memory before next config
    del gpu_data
    torch.cuda.empty_cache()
    
    # Print ranking
    print(f"\n RANKING (mean RMSE):")
    sorted_archs = sorted(results.items(), key=lambda x: np.mean(x[1]))
    for rank, (arch_name, rmses) in enumerate(sorted_archs, 1):
        rmses_arr = np.array(rmses)
        marker = " ⭐" if arch_name == "2-2-32" else ""
        print(f"   {rank}. {arch_name:<10} {rmses_arr.mean():.5f} ± "
              f"{rmses_arr.std():.5f}{marker}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", type=str, required=True,
                        choices=["Q1", "Q2", "both"])
    parser.add_argument("--qubit", type=str, required=True,
                        choices=["4", "5", "6", "Mix", "all"])
    parser.add_argument("--n_seeds", type=int, default=5,
                        choices=[1, 2, 3, 5, 10])
    parser.add_argument("--no_amp", action="store_true",
                        help="Disable mixed precision (slower but safer)")
    args = parser.parse_args()
    
    qubits = ["4", "5", "6", "Mix"] if args.qubit == "all" else [args.qubit]
    metrics = ["Q1", "Q2"] if args.metric == "both" else [args.metric]
    use_amp = not args.no_amp
    
    n_total = len(qubits) * len(metrics) * len(ARCHITECTURES) * args.n_seeds
    
    print(f"\n{'='*70}")
    print(f"⚡ FAST ABLATION (Audit-Aligned)")
    print(f"{'='*70}")
    print(f"   Configurations: {len(qubits) * len(metrics)}")
    print(f"   Total runs: {n_total}")
    print(f"   Estimated time: {n_total * 1.5:.0f}–{n_total * 2:.0f} min "
          f"(~{n_total*1.5/60:.1f}–{n_total*2/60:.1f} hours)")
    print(f"   Device: {DEVICE}")
    print(f"   AMP: {'ON ' if use_amp else 'OFF'}")
    
    overall_start = time.time()
    
    for m in metrics:
        for q in qubits:
            try:
                run_ablation(q, m, args.n_seeds, use_amp=use_amp)
            except Exception as e:
                print(f"\n Error qubit-{q} {m}: {e}")
                import traceback
                traceback.print_exc()
    
    total_elapsed = time.time() - overall_start
    print(f"\n{'='*70}")
    print(f" finished")
    print(f"   Total elapsed: {total_elapsed/3600:.2f} hours")
    print(f"   Results: {OUTPUT_DIR}/")
    print(f"\n NEXT: python a_paper_ablation_plot.py --metric {args.metric} --n_seeds {args.n_seeds}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()