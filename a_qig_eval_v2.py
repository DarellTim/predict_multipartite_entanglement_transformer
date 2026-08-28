
import os, sys, glob, argparse, csv, json
import numpy as np, torch
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import r2_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a_qig_train_v2 import METRIC_CFG, MArgs, load, QUBIT_CHOICES
from paper_model_qig_v2 import QIGModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def variant_of(folder, root):
    label = os.path.basename(folder).replace(root+"_qig_", "")
    cj = glob.glob(os.path.join(folder, "qubit-*", "config.json")) + [os.path.join(folder,"config.json")]
    for c in cj:
        if os.path.exists(c):
            return json.load(open(c)).get("variant", label), label
    return label, label   # gate/qig/fusion are valid variant names


@torch.no_grad()
def predict(model, g,a,qn,qa, idx, chunk=512):
    model.eval(); out=[]
    for s in range(0,len(idx),chunk):
        sub=idx[s:s+chunk]
        BO=torch.tensor(np.array([np.array(g[i])  for i in sub]),dtype=torch.float32,device=DEVICE)
        BA=torch.tensor(np.array([np.array(a[i])  for i in sub]),dtype=torch.float32,device=DEVICE)
        QN=torch.tensor(np.array([np.array(qn[i]) for i in sub]),dtype=torch.float32,device=DEVICE)
        QA=torch.tensor(np.array([np.array(qa[i]) for i in sub]),dtype=torch.float32,device=DEVICE)
        out.append(model(BO,BA,QN,QA).cpu().numpy())
    return np.concatenate(out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--metric", required=True, choices=["q1","q2"])
    p.add_argument("--qubit", required=True, choices=QUBIT_CHOICES)
    p.add_argument("--base_dir", default="GeneratedCircuits")
    A=p.parse_args()
    root=METRIC_CFG[A.metric]['root']
    data=load(A.metric,A.qubit,A.base_dir); dims=data[7]
    folders=sorted(glob.glob(f"{root}_qig_*"))
    folders=[f for f in folders if glob.glob(os.path.join(f,f"qubit-{A.qubit}","a_model_seed*.pth"))]
    if not folders: print(f"Belum ada model utk {A.metric} q{A.qubit}."); return
    print(f"\n{'#'*80}\n#  {A.metric.upper()}  qubit-{A.qubit}  (gate {dims[0]}x{dims[1]}, qig {dims[2]}x{dims[3]})\n{'#'*80}")
    hdr=f"{'variant':12}{'params':>10}{'seeds':6}{'RMSE':>17}{'R2':>14}{'rho':>14}{'tau':>14}"
    print(hdr); print("-"*len(hdr))
    res={}; rows=[]
    for folder in folders:
        variant,label=variant_of(folder,root)
        paths=sorted(glob.glob(os.path.join(folder,f"qubit-{A.qubit}","a_model_seed*.pth")))
        y=data[4][data[6]]; R={'RMSE':[],'R2':[],'rho':[],'tau':[]}; npar=None
        for pth in paths:
            m=QIGModel(MArgs(variant,dims)).to(DEVICE)
            m.load_state_dict(torch.load(pth,map_location=DEVICE))
            if npar is None: npar=sum(x.numel() for x in m.parameters())
            yp=predict(m,data[0],data[1],data[2],data[3],data[6])
            R['RMSE'].append(float(np.sqrt(np.mean((yp-y)**2)))); R['R2'].append(float(r2_score(y,yp)))
            R['rho'].append(float(spearmanr(yp,y).correlation)); R['tau'].append(float(kendalltau(yp,y).correlation))
        agg={k:(float(np.mean(v)),float(np.std(v))) for k,v in R.items()}; res[label]=agg
        f=lambda k:f"{agg[k][0]:.4f}±{agg[k][1]:.4f}"
        print(f"{label:12}{npar:>10,}{len(paths):<6}{f('RMSE'):>17}{f('R2'):>14}{f('rho'):>14}{f('tau'):>14}")
        rows.append([A.metric,A.qubit,label,npar,len(paths),agg['RMSE'][0],agg['RMSE'][1],
                     agg['rho'][0],agg['rho'][1],agg['tau'][0],agg['tau'][1]])
    print("-"*len(hdr))
    if 'fusion' in res and 'gate' in res:
        d=res['fusion']['RMSE'][0]-res['gate']['RMSE'][0]; dr=res['fusion']['rho'][0]-res['gate']['rho'][0]
        print(f"  fusion vs gate: ΔRMSE={d:+.4f}  Δrho={dr:+.4f}  -> "
              +("QIG WINS at this scale ✓" if (d<0 and dr>0) else "no gain / worse ✗"))
    for ctrl in ("gate_gate","gate_big"):
        if 'fusion' in res and ctrl in res:
            d=res['fusion']['RMSE'][0]-res[ctrl]['RMSE'][0]
            print(f"  fusion vs {ctrl}: ΔRMSE={d:+.4f}  -> "+("not capacity ✓" if d<0 else "≈capacity ✗"))
    os.makedirs("a_results_qig", exist_ok=True)
    out=f"a_results_qig/qig_verdict_{A.metric}_q{A.qubit}.csv"
    with open(out,"w",newline="") as fp:
        w=csv.writer(fp); w.writerow(["metric","qubit","variant","params","n_seeds",
            "RMSE_mean","RMSE_std","rho_mean","rho_std","tau_mean","tau_std"]); w.writerows(rows)
    print(f"\n Saved {out}")

if __name__=='__main__': main()