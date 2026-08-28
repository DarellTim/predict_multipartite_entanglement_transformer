
import os, sys, json, pickle, time, argparse
import numpy as np, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a_qig_train import (METRIC_CFG, ALL_SEEDS, BATCH_SIZE, LR, DEVICE,
                         DS, setup_seed, load, QUBITS)
from paper_model_qig import QIGModel

# control -> (variant, hidden_dim)
CONTROLS = {"gate_gate": ("gate_gate", 32), "gate_big": ("gate", 64)}


class MArgs:
    def __init__(self, variant, hidden_dim):
        self.variant = variant; self.hidden_dim = hidden_dim
        self.nhead = 2; self.num_layers = 2; self.dropout = True; self.dropratio = 0.1


def folder_for(metric, control):
    variant, hd = CONTROLS[control]
    root = f"{METRIC_CFG[metric]['root']}_qig_{control}"   # e.g. a_Model_Q2_qig_gate_gate / _gate_big
    return root, variant, hd


def train_seed(seed, data, save_dir, variant, hidden_dim, epochs):
    g,a,qn,qa,t,tr,te = data
    setup_seed(seed)
    tl = DataLoader(DS(tr,g,a,qn,qa,t), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    vl = DataLoader(DS(te,g,a,qn,qa,t), batch_size=BATCH_SIZE, pin_memory=True)
    model = QIGModel(MArgs(variant, hidden_dim)).to(DEVICE)
    crit = nn.MSELoss(); opt = optim.Adam(model.parameters(), lr=LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t0 = time.time(); last = 0.0
    for ep in range(1, epochs+1):
        model.train()
        for bo,ba,bqn,bqa,bt in tl:
            bo,ba,bqn,bqa,bt = [x.to(DEVICE) for x in (bo,ba,bqn,bqa,bt)]
            opt.zero_grad(); crit(model(bo,ba,bqn,bqa), bt).backward(); opt.step()
        model.eval(); v=0.0
        with torch.no_grad():
            for bo,ba,bqn,bqa,bt in vl:
                bo,ba,bqn,bqa,bt = [x.to(DEVICE) for x in (bo,ba,bqn,bqa,bt)]
                v += crit(model(bo,ba,bqn,bqa), bt).item()*bo.size(0)
        last = v/len(vl.dataset); sch.step()
    torch.save(model.state_dict(), os.path.join(save_dir, f"a_model_seed{seed}.pth"))
    print(f"      seed{seed} te={last:.5f} | {time.time()-t0:.1f}s", flush=True)
    return last


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--metric", required=True, choices=["q1","q2"])
    p.add_argument("--qubit", required=True, choices=QUBITS+["all"])
    p.add_argument("--control", required=True, choices=list(CONTROLS))
    p.add_argument("--base_dir", default="GeneratedCircuits")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--n_seeds", type=int, default=10)
    A=p.parse_args(); seeds=ALL_SEEDS[:A.n_seeds]
    root, variant, hd = folder_for(A.metric, A.control)
    npar = sum(x.numel() for x in QIGModel(MArgs(variant,hd)).parameters())
    os.makedirs(root, exist_ok=True)
    json.dump({"variant":variant,"hidden_dim":hd,"nhead":2,"num_layers":2,
               "control":A.control,"params":npar}, open(os.path.join(root,"config.json"),"w"))
    for q in (QUBITS if A.qubit=="all" else [A.qubit]):
        sd=f"{root}/qubit-{q}"; os.makedirs(sd, exist_ok=True)
        json.dump({"variant":variant,"hidden_dim":hd,"nhead":2,"num_layers":2,
                   "control":A.control,"params":npar}, open(os.path.join(sd,"config.json"),"w"))
        print(f"\n{'='*70}\n {A.metric.upper()} q{q} | control={A.control} (variant={variant},h={hd},{npar:,} params)\n -> {sd}\n{'='*70}")
        data=load(A.metric,q,A.base_dir)
        losses=[train_seed(s,data,sd,variant,hd,A.epochs) for s in seeds]
        print(f" {A.metric} q{q} [{A.control}] final test loss mean={np.mean(losses):.5f} std={np.std(losses):.5f}")
    print("\n finished")

if __name__=='__main__': main()