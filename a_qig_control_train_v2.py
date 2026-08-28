
import os, sys, json, pickle, time, argparse
import numpy as np, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a_qig_train_v2 import METRIC_CFG, ALL_SEEDS, BATCH_SIZE, LR, DEVICE, DS, setup_seed, load, QUBIT_CHOICES, MArgs
from paper_model_qig_v2 import QIGModel
CONTROLS={"gate_gate":("gate_gate",32),"gate_big":("gate",64)}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--metric",required=True,choices=["q1","q2"]); p.add_argument("--qubit",required=True,choices=QUBIT_CHOICES)
    p.add_argument("--control",required=True,choices=list(CONTROLS)); p.add_argument("--base_dir",default="GeneratedCircuits")
    p.add_argument("--epochs",type=int,default=100); p.add_argument("--n_seeds",type=int,default=10)
    A=p.parse_args(); seeds=ALL_SEEDS[:A.n_seeds]; variant,hd=CONTROLS[A.control]
    data=load(A.metric,A.qubit,A.base_dir); dims=data[7]
    root=f"{METRIC_CFG[A.metric]['root']}_qig_{A.control}"; sd=f"{root}/qubit-{A.qubit}"; os.makedirs(sd,exist_ok=True)
    npar=sum(x.numel() for x in QIGModel(MArgs(variant,dims,hidden_dim=hd)).parameters())
    json.dump({"variant":variant,"hidden_dim":hd,"control":A.control,"params":npar},open(os.path.join(sd,"config.json"),"w"))
    print(f"\n{A.metric.upper()} q{A.qubit} {A.control} (variant={variant},h={hd},{npar:,}p) dims{dims}")
    g,a,qn,qa,t,tr,te,_=data
    for s in seeds:
        setup_seed(s)
        tl=DataLoader(DS(tr,g,a,qn,qa,t),batch_size=BATCH_SIZE,shuffle=True,pin_memory=True)
        vl=DataLoader(DS(te,g,a,qn,qa,t),batch_size=BATCH_SIZE,pin_memory=True)
        model=QIGModel(MArgs(variant,dims,hidden_dim=hd)).to(DEVICE)
        crit=nn.MSELoss(); opt=optim.Adam(model.parameters(),lr=LR); sch=optim.lr_scheduler.CosineAnnealingLR(opt,T_max=A.epochs)
        t0=time.time(); last=0
        for ep in range(A.epochs):
            model.train()
            for bo,ba,bqn,bqa,bt in tl:
                bo,ba,bqn,bqa,bt=[x.to(DEVICE) for x in (bo,ba,bqn,bqa,bt)]
                opt.zero_grad(); crit(model(bo,ba,bqn,bqa),bt).backward(); opt.step()
            model.eval(); v=0
            with torch.no_grad():
                for bo,ba,bqn,bqa,bt in vl:
                    bo,ba,bqn,bqa,bt=[x.to(DEVICE) for x in (bo,ba,bqn,bqa,bt)]
                    v+=crit(model(bo,ba,bqn,bqa),bt).item()*bo.size(0)
            last=v/len(vl.dataset); sch.step()
        torch.save(model.state_dict(),os.path.join(sd,f"a_model_seed{s}.pth"))
        print(f"   seed{s} te={last:.5f} {time.time()-t0:.1f}s",flush=True)
    print(" done")
if __name__=='__main__': main()