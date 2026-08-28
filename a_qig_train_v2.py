
import os, sys, pickle, random, time, argparse
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_qig_v2 import QIGModel

ALL_SEEDS = list(range(0, 10000, 1000))
BATCH_SIZE, LR = 64, 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
METRIC_CFG = {
    'q1': dict(graph_folder='Graph_Entanglement', label_file='list_ent.pkl',   root='a_Model_Q1'),
    'q2': dict(graph_folder='Graph_Scott2',       label_file='list_scott2.pkl', root='a_Model_Q2'),
}
QUBIT_CHOICES = ["4", "5", "6", "7", "8", "Mix"]


class MArgs:
    def __init__(self, variant, dims, hidden_dim=32, nhead=2, num_layers=2):
        self.variant = variant; self.hidden_dim = hidden_dim
        self.nhead = nhead; self.num_layers = num_layers
        self.dropout = True; self.dropratio = 0.1
        self.gate_nodes, self.gate_dim, self.qig_nodes, self.qig_dim = dims


class DS(Dataset):
    def __init__(s, idx, g, a, qn, qa, t):
        s.idx=idx; s.g=g; s.a=a; s.qn=qn; s.qa=qa; s.t=t
    def __len__(s): return len(s.idx)
    def __getitem__(s, k):
        i=s.idx[k]
        return (torch.tensor(np.array(s.g[i]),  dtype=torch.float32),
                torch.tensor(np.array(s.a[i]),  dtype=torch.float32),
                torch.tensor(np.array(s.qn[i]), dtype=torch.float32),
                torch.tensor(np.array(s.qa[i]), dtype=torch.float32),
                torch.tensor(s.t[i],            dtype=torch.float32))


def setup_seed(s):
    torch.manual_seed(s); torch.cuda.manual_seed_all(s); np.random.seed(s); random.seed(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def load(metric, q, base_dir):
    cfg = METRIC_CFG[metric]; folder = f"{base_dir}/qubit-{q}/{cfg['graph_folder']}"
    L = lambda n: pickle.load(open(os.path.join(folder, n), "rb"))
    g, a = L('list_graph.pkl'), L('list_adj.pkl')
    qn_p = os.path.join(folder, 'list_qig_nodes.pkl')
    if not os.path.exists(qn_p):
        print(f" QIG belum di-encode ({qn_p}). Jalankan qig_encoding_v2.py --qubits {q}"); sys.exit(1)
    qn, qa = L('list_qig_nodes.pkl'), L('list_qig_adj.pkl')
    t = np.array([x[2] for x in L(cfg['label_file'])], dtype=np.float32)
    qd = f"{base_dir}/qubit-{q}"
    tr = pickle.load(open(os.path.join(qd, f"a_train_indices_{metric}.pkl"), "rb"))
    te = pickle.load(open(os.path.join(qd, f"a_test_indices_{metric}.pkl"), "rb"))
    # infer dims from data
    dims = (np.array(g[0]).shape[0], np.array(g[0]).shape[1],
            np.array(qn[0]).shape[0], np.array(qn[0]).shape[1])
    return g, a, qn, qa, t, tr, te, dims


def train_seed(seed, data, save_dir, variant, epochs):
    g,a,qn,qa,t,tr,te,dims = data
    setup_seed(seed)
    tl = DataLoader(DS(tr,g,a,qn,qa,t), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    vl = DataLoader(DS(te,g,a,qn,qa,t), batch_size=BATCH_SIZE, pin_memory=True)
    model = QIGModel(MArgs(variant, dims)).to(DEVICE)
    crit = nn.MSELoss(); opt = optim.Adam(model.parameters(), lr=LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist={'train_loss':[],'test_loss':[]}; t0=time.time()
    for ep in range(1, epochs+1):
        model.train()
        for bo,ba,bqn,bqa,bt in tl:
            bo,ba,bqn,bqa,bt=[x.to(DEVICE) for x in (bo,ba,bqn,bqa,bt)]
            opt.zero_grad(); crit(model(bo,ba,bqn,bqa),bt).backward(); opt.step()
        model.eval(); v=0.0
        with torch.no_grad():
            for bo,ba,bqn,bqa,bt in vl:
                bo,ba,bqn,bqa,bt=[x.to(DEVICE) for x in (bo,ba,bqn,bqa,bt)]
                v+=crit(model(bo,ba,bqn,bqa),bt).item()*bo.size(0)
        v/=len(vl.dataset); sch.step()
        hist['train_loss'].append(0); hist['test_loss'].append(v)
        if ep%25==0 or ep==1: print(f"      ep{ep:3d}/{epochs} te{v:.5f}", flush=True)
    torch.save(model.state_dict(), os.path.join(save_dir, f"a_model_seed{seed}.pth"))
    pickle.dump(hist, open(os.path.join(save_dir, f"a_history_seed{seed}.pkl"), "wb"))
    print(f"      seed{seed} saved | {time.time()-t0:.1f}s")
    return hist['test_loss'][-1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--metric", required=True, choices=["q1","q2"])
    p.add_argument("--qubit", required=True, choices=QUBIT_CHOICES)
    p.add_argument("--variant", required=True, choices=["gate","qig","fusion"])
    p.add_argument("--base_dir", default="GeneratedCircuits")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--n_seeds", type=int, default=10)
    A=p.parse_args(); seeds=ALL_SEEDS[:A.n_seeds]
    root=f"{METRIC_CFG[A.metric]['root']}_qig_{A.variant}"; sd=f"{root}/qubit-{A.qubit}"
    os.makedirs(sd, exist_ok=True)
    data=load(A.metric,A.qubit,A.base_dir)
    print(f"\n{'='*70}\n {A.metric.upper()} q{A.qubit} | {A.variant} | dims(gate {data[7][0]}x{data[7][1]}, "
          f"qig {data[7][2]}x{data[7][3]}) -> {sd}\n{'='*70}")
    print(f"   train {len(data[5])} test {len(data[6])} | target [{data[4].min():.4f},{data[4].max():.4f}]")
    losses=[train_seed(s,data,sd,A.variant,A.epochs) for s in seeds]
    print(f" {A.metric} q{A.qubit} [{A.variant}] final test loss mean={np.mean(losses):.5f} std={np.std(losses):.5f}")

if __name__=='__main__': main()