
import os
import sys
import pickle
import random
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from scipy.stats import gaussian_kde

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


SEEDS = list(range(0, 10000, 1000))
EPOCHS = 100
BATCH_SIZE = 64
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"

# Anti-saturation hyperparameters
WEIGHT_ALPHA = 0.5    # Sample weighting strength (0=uniform, 1=full inverse)
HUBER_DELTA = 0.05    # Huber loss transition point


class ModelArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = True
    dropratio = 0.1


class TransformerPredictorHardtanh(nn.Module):
    """
    Same architecture as TransformerPredictor BUT:
    - Replace sigmoid with hardtanh (clamped to [0, 1])
    - Constant gradient inside range, no compression
    - Can reach exactly 0 and 1 (sigmoid never can)
    """
    def __init__(self, arg):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=arg.hidden_dim,
            nhead=arg.nhead,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=arg.num_layers
        )
        self.gate_embedding = nn.Linear(10, arg.hidden_dim, bias=False)
      
        nn.init.kaiming_uniform_(self.gate_embedding.weight, a=0, mode='fan_in', nonlinearity='leaky_relu')
        
        self.positional_mlp = nn.Linear(41, arg.hidden_dim)
        self.fc1 = nn.Linear(arg.hidden_dim, 1)
        self.drop = nn.Dropout(p=arg.dropratio if hasattr(arg, 'dropout') and arg.dropout else 0.0)
        self.fc2 = nn.Linear(41, 1)

    def forward(self, ops, adj):
        ops = ops.float()
        adj = adj.float()
        operational = self.gate_embedding(ops)
        positional = self.positional_mlp(adj)
        input_feature = operational + positional
        output_feature = self.transformer_encoder(input_feature)
        out = self.fc1(output_feature)
        out = self.drop(out)
        out = out.view(out.size(0), -1)
        out = F.leaky_relu(out, negative_slope=0.01)
        out = self.fc2(out)
        out = out.view(-1)
        # ANTI-SATURATION: hardtanh clamped to [0, 1]
        # Constant gradient inside, can reach exactly 0 and 1
        out = torch.clamp(out, min=0.0, max=1.0)
        return out

def compute_sample_weights(targets, alpha=WEIGHT_ALPHA):
    """
    Compute per-sample weights using inverse density.
    Tail samples (rare values) get higher weight.
    """
    targets = np.asarray(targets, dtype=np.float64)
    
   
    try:
        kde = gaussian_kde(targets, bw_method=0.05)
        densities = kde(targets)
    except Exception:
        # Fallback: histogram-based
        hist, edges = np.histogram(targets, bins=50, density=True)
        densities = np.zeros_like(targets)
        for i, t in enumerate(targets):
            bin_idx = min(np.searchsorted(edges, t) - 1, len(hist) - 1)
            densities[i] = max(hist[bin_idx], 1e-6)
    
    weights = 1.0 / (densities + 1e-6) ** alpha
    
    # Normalize so mean(weights) = 1 (preserves loss scale)
    weights = weights / weights.mean()
    
    # Cap at 5x to prevent extreme weights from few outliers
    weights = np.clip(weights, 0.1, 5.0)
    
    return weights.astype(np.float32)


def weighted_huber_loss(pred, target, weights, delta=HUBER_DELTA):
    """Combined Huber loss + per-sample weighting"""
    diff = pred - target
    abs_diff = torch.abs(diff)
    
    # Huber: quadratic for small errors, linear for large
    quadratic = 0.5 * diff ** 2
    linear = delta * (abs_diff - 0.5 * delta)
    loss = torch.where(abs_diff <= delta, quadratic, linear)
    
    return (weights * loss).mean()


class WeightedCircuitDataset(Dataset):
    def __init__(self, indices, graph_list, adj_list, target_list, weight_list):
        self.indices = indices
        self.graph_list = graph_list
        self.adj_list = adj_list
        self.target_list = target_list
        self.weight_list = weight_list

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        ops = torch.tensor(self.graph_list[real_idx], dtype=torch.float32)
        adj = torch.tensor(self.adj_list[real_idx], dtype=torch.float32)
        target = torch.tensor(self.target_list[real_idx], dtype=torch.float32)
        weight = torch.tensor(self.weight_list[real_idx], dtype=torch.float32)
        return ops, adj, target, weight


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data(qubit_label, metric):
    if metric == 'Q1':
        folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Entanglement"
        label_file = 'list_ent.pkl'
        metric_idx = 'q1'
    else:
        folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Scott2"
        label_file = 'list_scott2.pkl'
        metric_idx = 'q2'
    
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
    
    with open(train_idx_path, 'rb') as f:
        train_idx = pickle.load(f)
    with open(test_idx_path, 'rb') as f:
        test_idx = pickle.load(f)
    
    return graphs, adjs, targets, train_idx, test_idx


def train_one_seed(qubit_label, seed, graphs, adjs, targets, weights,
                   train_idx, test_idx, save_dir):
    print(f"\n   🌱 Seed={seed}", flush=True)
    setup_seed(seed)
    
    train_ds = WeightedCircuitDataset(train_idx, graphs, adjs, targets, weights)
    test_ds = WeightedCircuitDataset(test_idx, graphs, adjs, targets, weights)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, pin_memory=True)
    
    model = TransformerPredictorHardtanh(ModelArgs()).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    history = {'train_loss': [], 'test_mse': []}
    t_start = time.time()
    
    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        train_loss = 0.0
        for batch_ops, batch_adj, batch_target, batch_weight in train_loader:
            batch_ops = batch_ops.to(DEVICE)
            batch_adj = batch_adj.to(DEVICE)
            batch_target = batch_target.to(DEVICE)
            batch_weight = batch_weight.to(DEVICE)
            
            optimizer.zero_grad()
            pred = model(batch_ops, batch_adj)
            loss = weighted_huber_loss(pred, batch_target, batch_weight)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_ops.size(0)
        train_loss /= len(train_loader.dataset)
        
        # Test (use UNWEIGHTED MSE for comparable metric)
        model.eval()
        test_mse = 0.0
        with torch.no_grad():
            for batch_ops, batch_adj, batch_target, _ in test_loader:
                batch_ops = batch_ops.to(DEVICE)
                batch_adj = batch_adj.to(DEVICE)
                batch_target = batch_target.to(DEVICE)
                pred = model(batch_ops, batch_adj)
                test_mse += ((pred - batch_target) ** 2).sum().item()
        test_mse /= len(test_loader.dataset)
        
        scheduler.step()
        history['train_loss'].append(train_loss)
        history['test_mse'].append(test_mse)
        
        if epoch % 25 == 0 or epoch == 1 or epoch == EPOCHS:
            print(f"      Epoch {epoch:3d}/{EPOCHS} | Train Huber: {train_loss:.5f} | "
                  f"Test MSE: {test_mse:.5f}", flush=True)
    
    elapsed = time.time() - t_start
    final_test_mse = history['test_mse'][-1]
    final_test_rmse = np.sqrt(final_test_mse)
    
    # Save with antisat_ prefix
    model_path = os.path.join(save_dir, f"antisat_model_seed{seed}.pth")
    torch.save(model.state_dict(), model_path)
    
    history_path = os.path.join(save_dir, f"antisat_history_seed{seed}.pkl")
    with open(history_path, 'wb') as f:
        pickle.dump(history, f)
    
    print(f" Final RMSE={final_test_rmse:.5f}, elapsed={elapsed:.1f}s")
    return final_test_rmse


def train_qubit_metric(qubit_label, metric):
    print(f"\n{'='*70}")
    print(f" ANTI-SATURATION TRAINING: Qubit-{qubit_label} {metric}")
    print(f"{'='*70}")
    print(f"   Strategies COMBINED:")
    print(f"    Hardtanh activation (vs sigmoid)")
    print(f"    Huber loss δ={HUBER_DELTA} (vs MSE)")
    print(f"     Sample weights α={WEIGHT_ALPHA} (inverse density)")
    print(f"   Seeds: 10 ({SEEDS[0]}–{SEEDS[-1]})")
    
    print(f"\n Loading data...")
    graphs, adjs, targets, train_idx, test_idx = load_data(qubit_label, metric)
    print(f"   Train: {len(train_idx)}, Test: {len(test_idx)}")
    print(f"   {metric} range: [{targets.min():.4f}, {targets.max():.4f}]")
    
    # Compute sample weights using TRAIN targets only
    print(f"\n Computing sample weights (alpha={WEIGHT_ALPHA})...")
    train_targets = targets[train_idx]
    train_weights_only = compute_sample_weights(train_targets)
    
    weights = np.ones_like(targets, dtype=np.float32)
    for i, idx in enumerate(train_idx):
        weights[idx] = train_weights_only[i]
    
    print(f"   Weight range: [{train_weights_only.min():.3f}, {train_weights_only.max():.3f}]")
    print(f"   Weight mean (should be ~1): {train_weights_only.mean():.3f}")
    
    print(f"\n   Mean weight per target bin (verifies tail upweighting):")
    bins = [0, 0.20, 0.35, 0.50, 0.55, 0.60, 0.70]
    for i in range(len(bins) - 1):
        mask = (train_targets >= bins[i]) & (train_targets < bins[i+1])
        if mask.sum() > 0:
            mean_w = train_weights_only[mask].mean()
            indicator = " ← HIGHER" if mean_w > 1.5 else ""
            print(f"     [{bins[i]:.2f}, {bins[i+1]:.2f}): n={mask.sum():>4d}, "
                  f"mean weight={mean_w:.3f}{indicator}")
    
    # Save dir (same as baseline, different prefix)
    if metric == 'Q1':
        save_dir = f"a_Model_Entanglement_Q1/qubit-{qubit_label}"
    else:
        save_dir = f"a_Model_Scott2_Q2/qubit-{qubit_label}"
    os.makedirs(save_dir, exist_ok=True)
    
    final_rmses = []
    for seed in SEEDS:
        rmse = train_one_seed(qubit_label, seed, graphs, adjs, targets, weights,
                              train_idx, test_idx, save_dir)
        final_rmses.append(rmse)
    
    print(f"\n Summary {metric} Qubit-{qubit_label}:")
    print(f"   Final RMSE: {np.mean(final_rmses):.5f} ± {np.std(final_rmses):.5f}")
    print(f"   (Compare to baseline RMSE in earlier evaluations)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qubit", type=str, required=True,
                        choices=["4", "5", "6", "Mix", "all"])
    parser.add_argument("--metric", type=str, required=True,
                        choices=["Q1", "Q2", "both"])
    args = parser.parse_args()
    
    qubits = ["4", "5", "6", "Mix"] if args.qubit == "all" else [args.qubit]
    metrics = ["Q1", "Q2"] if args.metric == "both" else [args.metric]
    
    total_start = time.time()
    for q in qubits:
        for m in metrics:
            train_qubit_metric(q, m)
    
    print(f"\n finished")
    print(f"   Total elapsed: {(time.time()-total_start)/60:.1f} min")


if __name__ == '__main__':
    main()