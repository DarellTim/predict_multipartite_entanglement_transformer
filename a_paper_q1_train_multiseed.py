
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
from torch.utils.data import Dataset, DataLoader

# Import audit-aligned model
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_transformer import TransformerPredictor

# CONFIG

SEEDS = list(range(0, 10000, 1000))  # [0, 1000, 2000, ..., 9000]
EPOCHS = 100
BATCH_SIZE = 64
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"


class ModelArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = True
    dropratio = 0.1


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
    """Full reproducibility setup"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data_for_qubit(qubit_label):
    """Load graph data + targets + indices"""
    folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Entanglement"
    
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    with open(os.path.join(folder, 'list_ent.pkl'), 'rb') as f:
        labels_raw = pickle.load(f)
    
    # Extract MW value [qubit, gate_num, mw_val]
    targets = np.array([item[2] for item in labels_raw], dtype=np.float32)
    
    # Load indices (audit-aligned split)
    qubit_dir = f"{BASE_DIR}/qubit-{qubit_label}"
    train_idx_path = os.path.join(qubit_dir, "a_train_indices_q1.pkl")
    test_idx_path = os.path.join(qubit_dir, "a_test_indices_q1.pkl")
    
    if not os.path.exists(train_idx_path):
        print(f" Indices tidak ditemukan! Jalankan a_paper_q1_split_traintest.py dulu.")
        sys.exit(1)
    
    with open(train_idx_path, 'rb') as f:
        train_idx = pickle.load(f)
    with open(test_idx_path, 'rb') as f:
        test_idx = pickle.load(f)
    
    return graphs, adjs, targets, train_idx, test_idx


def train_one_seed(qubit_label, seed, graphs, adjs, targets, train_idx, test_idx,
                    save_dir):
    """Train satu run dengan seed tertentu, save model + history"""
    print(f"\n  Seed={seed}", flush=True)
    setup_seed(seed)
    
    train_ds = CircuitDataset(train_idx, graphs, adjs, targets)
    test_ds = CircuitDataset(test_idx, graphs, adjs, targets)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, pin_memory=True)
    
    model = TransformerPredictor(ModelArgs()).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    history = {'train_loss': [], 'test_loss': []}
    
    t_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        train_loss = 0.0
        for batch_ops, batch_adj, batch_target in train_loader:
            batch_ops = batch_ops.to(DEVICE)
            batch_adj = batch_adj.to(DEVICE)
            batch_target = batch_target.to(DEVICE)
            
            optimizer.zero_grad()
            pred = model(batch_ops, batch_adj)
            loss = criterion(pred, batch_target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_ops.size(0)
        train_loss /= len(train_loader.dataset)
        
        # Test loss (dihitung tapi TIDAK dipakai untuk model selection)
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for batch_ops, batch_adj, batch_target in test_loader:
                batch_ops = batch_ops.to(DEVICE)
                batch_adj = batch_adj.to(DEVICE)
                batch_target = batch_target.to(DEVICE)
                pred = model(batch_ops, batch_adj)
                loss = criterion(pred, batch_target)
                test_loss += loss.item() * batch_ops.size(0)
        test_loss /= len(test_loader.dataset)
        
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)
        
        if epoch % 25 == 0 or epoch == 1:
            print(f"      Epoch {epoch:3d}/{EPOCHS} | Train: {train_loss:.5f} | Test: {test_loss:.5f}",
                  flush=True)
    
    elapsed = time.time() - t_start
    
    # SAVE FINAL EPOCH (no cherry-picking)
    model_path = os.path.join(save_dir, f"a_model_seed{seed}.pth")
    torch.save(model.state_dict(), model_path)
    
    history_path = os.path.join(save_dir, f"a_history_seed{seed}.pkl")
    with open(history_path, 'wb') as f:
        pickle.dump(history, f)
    
    print(f"      ✓ Saved (final epoch). Elapsed: {elapsed:.1f}s")
    return history['test_loss'][-1]  # Return final test loss


def train_qubit(qubit_label):
    print(f"\n{'='*70}")
    print(f" Training MW (Q₁) untuk Qubit-{qubit_label}")
    print(f"{'='*70}")
    print(f"   Seeds: {SEEDS}")
    print(f"   Epochs: {EPOCHS}, Batch: {BATCH_SIZE}, LR: {LR}")
    print(f"   Device: {DEVICE}")
    
    # Load data once
    print(f"\n Loading data...")
    graphs, adjs, targets, train_idx, test_idx = load_data_for_qubit(qubit_label)
    print(f"   Train: {len(train_idx)}, Test: {len(test_idx)}")
    print(f"   MW range: [{targets.min():.4f}, {targets.max():.4f}]")
    
    # Save dir
    save_dir = f"a_Model_Entanglement_Q1/qubit-{qubit_label}"
    os.makedirs(save_dir, exist_ok=True)
    print(f"   Output: {save_dir}/")
    
    final_losses = []
    for seed in SEEDS:
        final_loss = train_one_seed(qubit_label, seed,
                                    graphs, adjs, targets,
                                    train_idx, test_idx, save_dir)
        final_losses.append(final_loss)
    
    print(f"\n Summary Qubit-{qubit_label}:")
    print(f"   Final test loss: mean={np.mean(final_losses):.5f}, "
          f"std={np.std(final_losses):.5f}")
    print(f"   Min: {min(final_losses):.5f}, Max: {max(final_losses):.5f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qubit", type=str, required=True,
                        choices=["4", "5", "6", "Mix", "all"])
    args = parser.parse_args()
    
    if args.qubit == "all":
        for q in ["4", "5", "6", "Mix"]:
            train_qubit(q)
    else:
        train_qubit(args.qubit)
    
    print("\n finished")


if __name__ == '__main__':
    main()