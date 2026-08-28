
import os, sys, glob, argparse, csv
import numpy as np, torch
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import r2_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a_qig_train import METRIC_CFG, ModelArgs, load
from paper_model_qig import QIGModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
QUBITS = ["4","5","6","Mix"]; VARIANTS = ["gate","qig","fusion"]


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


def eval_variant(metric, q, variant, data):
    g,a,qn,qa,t,tr,te = data
    root=f"{METRIC_CFG[metric]['root']}_qig_{variant}"
    paths=sorted(glob.glob(f"{root}/qubit-{q}/a_model_seed*.pth"))
    if not paths: return None, 0
    y=t[te]; R={'RMSE':[],'R2':[],'rho':[],'tau':[]}
    margs=ModelArgs(); margs.variant=variant
    for p in paths:
        m=QIGModel(margs).to(DEVICE); m.load_state_dict(torch.load(p, map_location=DEVICE))
        yp=predict(m,g,a,qn,qa,te)
        R['RMSE'].append(float(np.sqrt(np.mean((yp-y)**2))))
        R['R2'].append(float(r2_score(y,yp)))
        R['rho'].append(float(spearmanr(yp,y).correlation))
        R['tau'].append(float(kendalltau(yp,y).correlation))
    return {k:(float(np.mean(v)),float(np.std(v))) for k,v in R.items()}, len(paths)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--metric", choices=["q1","q2","all"], default="all")
    p.add_argument("--qubit", choices=QUBITS+["all"], default="all")
    p.add_argument("--base_dir", default="GeneratedCircuits")
    A=p.parse_args()
    metrics=["q1","q2"] if A.metric=="all" else [A.metric]
    qubits=QUBITS if A.qubit=="all" else [A.qubit]
    os.makedirs("a_results_qig", exist_ok=True); rows=[]
    gain_by_metric={}  # metric -> list of (fusion_rmse - gate_rmse)
    hdr=f"{'metric':7}{'qubit':6}{'variant':8}{'seeds':6}{'RMSE':>17}{'R2':>15}{'rho':>15}{'tau':>15}"
    for metric in metrics:
        print(f"\n{'#'*90}\n#  {metric.upper()}\n{'#'*90}\n{hdr}\n{'-'*len(hdr)}")
        gains=[]
        for q in qubits:
            try: data=load(metric,q,A.base_dir)
            except SystemExit: print(f"  {metric} q{q}: data/QIG belum ada, skip"); continue
            res={}
            for v in VARIANTS:
                agg,n=eval_variant(metric,q,v,data)
                if agg is None: print(f"  {metric:7}{q:6}{v:8}-- no models --"); continue
                res[v]=agg; f=lambda k:f"{agg[k][0]:.4f}±{agg[k][1]:.4f}"
                print(f"{metric:7}{q:6}{v:8}{n:<6}{f('RMSE'):>17}{f('R2'):>15}{f('rho'):>15}{f('tau'):>15}")
                rows.append([metric,q,v,n,agg['RMSE'][0],agg['RMSE'][1],agg['R2'][0],agg['R2'][1],
                             agg['rho'][0],agg['rho'][1],agg['tau'][0],agg['tau'][1]])
            if 'gate' in res and 'fusion' in res:
                d=res['fusion']['RMSE'][0]-res['gate']['RMSE'][0]; gains.append(d)
                dr=res['fusion']['rho'][0]-res['gate']['rho'][0]
                verd="fusion HELPS" if (d<0 and dr>0) else ("no help / worse" if d>=0 else "mixed")
                print(f"{'':7}{q:6}{'Δfus-gate':8}{'':6}{d:>+17.4f}{'':>15}{dr:>+15.4f}{'':>15}  [{verd}]")
            print("-"*len(hdr))
        if gains: gain_by_metric[metric]=float(np.mean(gains))

    # directional verdict
    if 'q1' in gain_by_metric and 'q2' in gain_by_metric:
        g1,g2=gain_by_metric['q1'],gain_by_metric['q2']
        print(f"\n{'='*90}\n DIRECTIONAL VERDICT (mean ΔRMSE fusion-gate, negative = QIG helps)")
        print(f"   Q1: {g1:+.4f}   Q2: {g2:+.4f}")
        if g2 < g1 and g2 < 0:
            print("   -> QIG helps MORE on Q2 than Q1  =>  captures multipartite-relevant signal ✓")
        elif g1>=0 and g2>=0:
            print("   -> QIG helps NEITHER  =>  redundant (like edge-typed). Report as honest negative.")
        else:
            print("   -> mixed / inconclusive. Treat cautiously.")
        print('='*90)

    if rows:
        out="a_results_qig/qig_comparison.csv"
        with open(out,"w",newline="") as f:
            w=csv.writer(f); w.writerow(["metric","qubit","variant","n_seeds",
                "RMSE_mean","RMSE_std","R2_mean","R2_std","rho_mean","rho_std","tau_mean","tau_std"])
            w.writerows(rows)
        print(f"\n Saved {out}")
    else:
        print("\n Belum ada model. Latih dulu dengan a_qig_train.py")

if __name__=='__main__': main()