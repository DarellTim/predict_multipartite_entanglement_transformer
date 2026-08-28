
import os, sys, pickle, random, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_transformer_edgetyped import TransformerPredictor

ALL_SEEDS = list(range(0, 10000, 1000))          # [0,1000,...,9000]
BATCH_SIZE = 64
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# metric-specific constants (match the originals)
METRIC_CFG = {
    'q1': dict(graph_folder='Graph_Entanglement', label_file='list_ent.pkl',
               model_root='a_Model_Entanglement_Q1'),
    'q2': dict(graph_folder='Graph_Scott2',       label_file='list_scott2.pkl',
               model_root='a_Model_Scott2_Q2'),
}
QUBITS = ["4", "5", "6", "Mix"]


class ModelArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = True
    dropratio = 0.1
    edge_typed = True   # overwritten per-run from CLI


class CircuitDataset(Dataset):
    def __init__(self, indices, graph_list, adj_list, target_list):
        self.indices = indices; self.graph_list = graph_list
        self.adj_list = adj_list; self.target_list = target_list
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        i = self.indices[idx]
        return (torch.tensor(self.graph_list[i], dtype=torch.float32),
                torch.tensor(self.adj_list[i],   dtype=torch.float32),
                torch.tensor(self.target_list[i], dtype=torch.float32))


def setup_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data(metric, qubit_label, base_dir):
    cfg = METRIC_CFG[metric]
    folder = f"{base_dir}/qubit-{qubit_label}/{cfg['graph_folder']}"
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f: graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f: adjs = pickle.load(f)
    with open(os.path.join(folder, cfg['label_file']), 'rb') as f: labels_raw = pickle.load(f)
    targets = np.array([item[2] for item in labels_raw], dtype=np.float32)

    qdir = f"{base_dir}/qubit-{qubit_label}"
    tr_p = os.path.join(qdir, f"a_train_indices_{metric}.pkl")
    te_p = os.path.join(qdir, f"a_test_indices_{metric}.pkl")
    if not os.path.exists(tr_p):
        print(f" Indices tidak ditemukan ({tr_p}). Jalankan split dulu."); sys.exit(1)
    with open(tr_p, 'rb') as f: train_idx = pickle.load(f)
    with open(te_p, 'rb') as f: test_idx = pickle.load(f)
    return graphs, adjs, targets, train_idx, test_idx


def train_one_seed(seed, graphs, adjs, targets, train_idx, test_idx, save_dir,
                   edge_typed, epochs):
    setup_seed(seed)
    train_loader = DataLoader(CircuitDataset(train_idx, graphs, adjs, targets),
                              batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    test_loader = DataLoader(CircuitDataset(test_idx, graphs, adjs, targets),
                             batch_size=BATCH_SIZE, pin_memory=True)

    margs = ModelArgs(); margs.edge_typed = edge_typed
    model = TransformerPredictor(margs).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {'train_loss': [], 'test_loss': []}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train(); tr = 0.0
        for bo, ba, bt in train_loader:
            bo, ba, bt = bo.to(DEVICE), ba.to(DEVICE), bt.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(bo, ba), bt)
            loss.backward(); optimizer.step()
            tr += loss.item() * bo.size(0)
        tr /= len(train_loader.dataset)

        model.eval(); te = 0.0
        with torch.no_grad():
            for bo, ba, bt in test_loader:
                bo, ba, bt = bo.to(DEVICE), ba.to(DEVICE), bt.to(DEVICE)
                te += criterion(model(bo, ba), bt).item() * bo.size(0)
        te /= len(test_loader.dataset)
        scheduler.step()
        history['train_loss'].append(tr); history['test_loss'].append(te)
        if epoch % 25 == 0 or epoch == 1:
            print(f"      Epoch {epoch:3d}/{epochs} | Train {tr:.5f} | Test {te:.5f}", flush=True)

    torch.save(model.state_dict(), os.path.join(save_dir, f"a_model_seed{seed}.pth"))
    with open(os.path.join(save_dir, f"a_history_seed{seed}.pkl"), 'wb') as f:
        pickle.dump(history, f)
    print(f"      seed {seed} saved | {time.time()-t0:.1f}s")
    return history['test_loss'][-1]


def train_qubit(metric, qubit_label, edge_typed, base_dir, epochs, seeds):
    tag = "typed" if edge_typed else "baseline"
    root = f"{METRIC_CFG[metric]['model_root']}_{tag}"
    save_dir = f"{root}/qubit-{qubit_label}"
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n{'='*70}\n {metric.upper()} | qubit-{qubit_label} | encoding={tag} -> {save_dir}\n{'='*70}")
    graphs, adjs, targets, tr, te = load_data(metric, qubit_label, base_dir)
    print(f"   Train {len(tr)}, Test {len(te)} | target range [{targets.min():.4f},{targets.max():.4f}]")
    losses = [train_one_seed(s, graphs, adjs, targets, tr, te, save_dir, edge_typed, epochs)
              for s in seeds]
    print(f" Summary {metric} q{qubit_label} [{tag}]: final test loss "
          f"mean={np.mean(losses):.5f} std={np.std(losses):.5f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metric", required=True, choices=["q1", "q2"])
    p.add_argument("--qubit", required=True, choices=QUBITS + ["all"])
    p.add_argument("--edge_typed", type=int, required=True, choices=[0, 1],
                   help="1 = entanglement-aware typed adjacency (new) | 0 = baseline")
    p.add_argument("--base_dir", default="GeneratedCircuits")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--n_seeds", type=int, default=10)
    a = p.parse_args()
    seeds = ALL_SEEDS[:a.n_seeds]
    qubits = QUBITS if a.qubit == "all" else [a.qubit]
    for q in qubits:
        train_qubit(a.metric, q, bool(a.edge_typed), a.base_dir, a.epochs, seeds)
    print("\n selesai")


if __name__ == '__main__':
    main()