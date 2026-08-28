
import os, sys, pickle, random, time, argparse
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_qig import QIGModel

ALL_SEEDS = list(range(0, 10000, 1000))
BATCH_SIZE, LR = 64, 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
METRIC_CFG = {
    'q1': dict(graph_folder='Graph_Entanglement', label_file='list_ent.pkl',   root='a_Model_Q1'),
    'q2': dict(graph_folder='Graph_Scott2',       label_file='list_scott2.pkl', root='a_Model_Q2'),
}
QUBITS = ["4", "5", "6", "Mix"]


class ModelArgs:
    hidden_dim = 32; nhead = 2; num_layers = 2; dropout = True; dropratio = 0.1
    variant = "fusion"


class DS(Dataset):
    def __init__(self, idx, g, a, qn, qa, t):
        self.idx=idx; self.g=g; self.a=a; self.qn=qn; self.qa=qa; self.t=t
    def __len__(self): return len(self.idx)
    def __getitem__(self, k):
        i=self.idx[k]
        return (torch.tensor(self.g[i],  dtype=torch.float32),
                torch.tensor(self.a[i],  dtype=torch.float32),
                torch.tensor(self.qn[i], dtype=torch.float32),
                torch.tensor(self.qa[i], dtype=torch.float32),
                torch.tensor(self.t[i],  dtype=torch.float32))


def setup_seed(s):
    torch.manual_seed(s); torch.cuda.manual_seed_all(s); np.random.seed(s); random.seed(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def load(metric, q, base_dir):
    cfg = METRIC_CFG[metric]; folder = f"{base_dir}/qubit-{q}/{cfg['graph_folder']}"
    L = lambda name: pickle.load(open(os.path.join(folder, name), "rb"))
    g, a = L('list_graph.pkl'), L('list_adj.pkl')
    qn_p = os.path.join(folder, 'list_qig_nodes.pkl')
    if not os.path.exists(qn_p):
        print(f" QIG belum di-encode ({qn_p}). Jalankan qig_encoding.py dulu."); sys.exit(1)
    qn, qa = L('list_qig_nodes.pkl'), L('list_qig_adj.pkl')
    t = np.array([x[2] for x in L(cfg['label_file'])], dtype=np.float32)
    qd = f"{base_dir}/qubit-{q}"
    tr = pickle.load(open(os.path.join(qd, f"a_train_indices_{metric}.pkl"), "rb"))
    te = pickle.load(open(os.path.join(qd, f"a_test_indices_{metric}.pkl"), "rb"))
    return g, a, qn, qa, t, tr, te


def train_seed(seed, data, save_dir, variant, epochs):
    g,a,qn,qa,t,tr,te = data
    setup_seed(seed)
    tl = DataLoader(DS(tr,g,a,qn,qa,t), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    vl = DataLoader(DS(te,g,a,qn,qa,t), batch_size=BATCH_SIZE, pin_memory=True)
    margs = ModelArgs(); margs.variant = variant
    model = QIGModel(margs).to(DEVICE)
    crit = nn.MSELoss(); opt = optim.Adam(model.parameters(), lr=LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = {'train_loss':[], 'test_loss':[]}; t0=time.time()
    for ep in range(1, epochs+1):
        model.train(); tot=0.0
        for bo,ba,bqn,bqa,bt in tl:
            bo,ba,bqn,bqa,bt = [x.to(DEVICE) for x in (bo,ba,bqn,bqa,bt)]
            opt.zero_grad(); loss = crit(model(bo,ba,bqn,bqa), bt); loss.backward(); opt.step()
            tot += loss.item()*bo.size(0)
        tot/=len(tl.dataset)
        model.eval(); vt=0.0
        with torch.no_grad():
            for bo,ba,bqn,bqa,bt in vl:
                bo,ba,bqn,bqa,bt = [x.to(DEVICE) for x in (bo,ba,bqn,bqa,bt)]
                vt += crit(model(bo,ba,bqn,bqa), bt).item()*bo.size(0)
        vt/=len(vl.dataset); sch.step()
        hist['train_loss'].append(tot); hist['test_loss'].append(vt)
        if ep%25==0 or ep==1:
            print(f"      ep{ep:3d}/{epochs} tr{tot:.5f} te{vt:.5f}", flush=True)
    torch.save(model.state_dict(), os.path.join(save_dir, f"a_model_seed{seed}.pth"))
    pickle.dump(hist, open(os.path.join(save_dir, f"a_history_seed{seed}.pkl"), "wb"))
    print(f"      seed{seed} saved | {time.time()-t0:.1f}s")
    return hist['test_loss'][-1]


def train_qubit(metric, q, variant, base_dir, epochs, seeds):
    root = f"{METRIC_CFG[metric]['root']}_qig_{variant}"
    save_dir = f"{root}/qubit-{q}"; os.makedirs(save_dir, exist_ok=True)
    print(f"\n{'='*70}\n {metric.upper()} q{q} | variant={variant} -> {save_dir}\n{'='*70}")
    data = load(metric, q, base_dir)
    print(f"   train {len(data[5])} test {len(data[6])} | target [{data[4].min():.4f},{data[4].max():.4f}]")
    losses=[train_seed(s, data, save_dir, variant, epochs) for s in seeds]
    print(f" {metric} q{q} [{variant}] final test loss mean={np.mean(losses):.5f} std={np.std(losses):.5f}")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--metric", required=True, choices=["q1","q2"])
    p.add_argument("--qubit", required=True, choices=QUBITS+["all"])
    p.add_argument("--variant", required=True, choices=["gate","qig","fusion"])
    p.add_argument("--base_dir", default="GeneratedCircuits")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--n_seeds", type=int, default=10)
    a=p.parse_args(); seeds=ALL_SEEDS[:a.n_seeds]
    for q in (QUBITS if a.qubit=="all" else [a.qubit]):
        train_qubit(a.metric, q, a.variant, a.base_dir, a.epochs, seeds)
    print("\n finished")

if __name__=='__main__': main()