
import os, sys, glob, json, argparse, csv, re
import numpy as np, torch
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import r2_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a_qig_train import METRIC_CFG, load
from paper_model_qig import QIGModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
QUBITS = ["4","5","6","Mix"]


class MArgs:
    def __init__(s, variant, hidden_dim):
        s.variant=variant; s.hidden_dim=hidden_dim; s.nhead=2; s.num_layers=2
        s.dropout=True; s.dropratio=0.1


def get_config(folder, root):
    label = os.path.basename(folder).replace(root+"_qig_", "")   # gate/qig/fusion/gate_gate/gate_big
    # look for config.json at folder level, then any qubit-*/config.json
    cands = [os.path.join(folder,"config.json")] + glob.glob(os.path.join(folder,"qubit-*","config.json"))
    for cj in cands:
        if os.path.exists(cj):
            c=json.load(open(cj)); return c["variant"], c["hidden_dim"], label
    return label, 32, label   # fallback: originals (gate/qig/fusion) are valid variant names


@torch.no_grad()
def predict(model, g,a,qn,qa, idx, chunk=512):
    model.eval(); out=[]
    for s in range(0,len(idx),chunk):
        sub=idx[s:s+chunk]
        BO=torch.tensor(np.array([g[i]  for i in sub]),dtype=torch.float32,device=DEVICE)
        BA=torch.tensor(np.array([a[i]  for i in sub]),dtype=torch.float32,device=DEVICE)
        QN=torch.tensor(np.array([qn[i] for i in sub]),dtype=torch.float32,device=DEVICE)
        QA=torch.tensor(np.array([qa[i] for i in sub]),dtype=torch.float32,device=DEVICE)
        out.append(model(BO,BA,QN,QA).cpu().numpy())
    return np.concatenate(out)


def eval_folder(folder, variant, hd, data):
    g,a,qn,qa,t,tr,te = data
    paths=sorted(glob.glob(os.path.join(folder,"qubit-*","a_model_seed*.pth")))
    return None  # placeholder (per-qubit handled in main)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--metric", choices=["q1","q2","all"], default="all")
    p.add_argument("--qubit", choices=QUBITS+["all"], default="all")
    p.add_argument("--base_dir", default="GeneratedCircuits")
    A=p.parse_args()
    metrics=["q1","q2"] if A.metric=="all" else [A.metric]
    qubits=QUBITS if A.qubit=="all" else [A.qubit]
    os.makedirs("a_results_qig", exist_ok=True); rows=[]

    for metric in metrics:
        root=METRIC_CFG[metric]['root']
        folders=sorted(glob.glob(f"{root}_qig_*"))
        if not folders:
            print(f"\n{metric}: tidak ada folder {root}_qig_*"); continue
        print(f"\n{'#'*100}\n#  {metric.upper()}  — variants found: "
              f"{[os.path.basename(f).replace(root+'_qig_','') for f in folders]}\n{'#'*100}")
        hdr=f"{'qubit':6}{'variant':12}{'params':>9}{'seeds':6}{'RMSE':>17}{'R2':>14}{'rho':>14}{'tau':>14}"
        # store per (qubit,variant) RMSE mean for verdict
        table={}   # qubit -> variant -> dict
        for q in qubits:
            try: data=load(metric,q,A.base_dir)
            except SystemExit: print(f"  {metric} q{q}: data/QIG belum ada, skip"); continue
            print(f"\n{hdr}\n{'-'*len(hdr)}")
            table[q]={}
            for folder in folders:
                variant, hd, label = get_config(folder, root)
                paths=sorted(glob.glob(os.path.join(folder,f"qubit-{q}","a_model_seed*.pth")))
                if not paths:
                    continue
                y=data[4][data[6]]; R={'RMSE':[],'R2':[],'rho':[],'tau':[]}
                npar=None
                for pth in paths:
                    m=QIGModel(MArgs(variant,hd)).to(DEVICE)
                    m.load_state_dict(torch.load(pth,map_location=DEVICE))
                    if npar is None: npar=sum(x.numel() for x in m.parameters())
                    yp=predict(m,data[0],data[1],data[2],data[3],data[6])
                    R['RMSE'].append(float(np.sqrt(np.mean((yp-y)**2))))
                    R['R2'].append(float(r2_score(y,yp)))
                    R['rho'].append(float(spearmanr(yp,y).correlation))
                    R['tau'].append(float(kendalltau(yp,y).correlation))
                agg={k:(float(np.mean(v)),float(np.std(v))) for k,v in R.items()}
                table[q][label]=dict(agg=agg,params=npar,n=len(paths))
                f=lambda k:f"{agg[k][0]:.4f}±{agg[k][1]:.4f}"
                print(f"{q:6}{label:12}{npar:>9,}{len(paths):<6}{f('RMSE'):>17}{f('R2'):>14}{f('rho'):>14}{f('tau'):>14}")
                rows.append([metric,q,label,npar,len(paths),agg['RMSE'][0],agg['RMSE'][1],
                             agg['rho'][0],agg['rho'][1],agg['tau'][0],agg['tau'][1]])

        # ---- decisive verdict per metric (averaged over qubits present) ----
        def mean_rmse(variant):
            vals=[table[q][variant]['agg']['RMSE'][0] for q in table if variant in table[q]]
            return np.mean(vals) if vals else None
        fus, gg, gb, gate, qig = [mean_rmse(v) for v in ("fusion","gate_gate","gate_big","gate","qig")]
        print(f"\n{'='*100}\n VERDICT ({metric.upper()}, mean RMSE over qubits; lower = better)")
        def line(name,val): 
            print(f"   {name:22}: {val:.4f}" if val is not None else f"   {name:22}: (not trained)")
        line("fusion (gate+qig)",fus); line("gate_gate (gate+gate)",gg)
        line("gate_big (h=64)",gb); line("gate (baseline)",gate); line("qig (qubit-graph only)",qig)
        print()
        if fus is not None and gg is not None:
            d=fus-gg
            print(f"   [capacity+arch] fusion vs gate_gate: Δ={d:+.4f}  -> "
                  + ("QIG SIGNAL is the cause (not params/architecture) ✓" if d<0
                     else "NOT explained by QIG — fusion≈dual-gate ✗"))
        if fus is not None and gb is not None:
            d=fus-gb
            print(f"   [capacity]      fusion vs gate_big : Δ={d:+.4f}  -> "
                  + ("beats pure capacity ✓" if d<0 else "no better than a big gate ✗"))
        if qig is not None and gate is not None:
            d=qig-gate
            print(f"   [signal]        qig vs gate        : Δ={d:+.4f}  -> "
                  + ("qubit-graph alone beats baseline (info, not capacity) ✓" if d<0 else "qig alone weaker ✗"))
        print('='*100)

    if rows:
        out="a_results_qig/qig_control_verdict.csv"
        with open(out,"w",newline="") as f:
            w=csv.writer(f); w.writerow(["metric","qubit","variant","params","n_seeds",
                "RMSE_mean","RMSE_std","rho_mean","rho_std","tau_mean","tau_std"]); w.writerows(rows)
        print(f"\n Saved {out}")

if __name__=='__main__': main()