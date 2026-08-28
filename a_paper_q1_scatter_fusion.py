
import os
import sys
import math
import argparse
import csv
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import spearmanr, kendalltau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a_qig_train_v2 import METRIC_CFG, MArgs, load
from paper_model_qig_v2 import QIGModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = list(range(0, 10000, 1000))

@torch.no_grad()
def predict(model, g, a, qn, qa, idx, chunk=512):
    out = []
    for s in range(0, len(idx), chunk):
        sub = idx[s:s+chunk]
        BO = torch.tensor(np.array([np.array(g[i]) for i in sub]), dtype=torch.float32, device=DEVICE)
        BA = torch.tensor(np.array([np.array(a[i]) for i in sub]), dtype=torch.float32, device=DEVICE)
        QN = torch.tensor(np.array([np.array(qn[i]) for i in sub]), dtype=torch.float32, device=DEVICE)
        QA = torch.tensor(np.array([np.array(qa[i]) for i in sub]), dtype=torch.float32, device=DEVICE)
        out.append(model(BO, BA, QN, QA).cpu().numpy())
    return np.concatenate(out)

def compute_stats(targets, preds):
    rmse = np.sqrt(mean_squared_error(targets, preds))
    rho, _ = spearmanr(targets, preds)
    tau, _ = kendalltau(targets, preds)
    r2 = r2_score(targets, preds)
    return rmse, rho, tau, r2

def plot_hexbin(ax, targets, preds, title, display_name, cmap_name, max_val=0.8):
    rmse, rho, tau, r2 = compute_stats(targets, preds)
    hi = max(float(np.max(targets)), float(np.max(preds)))
    if hi > max_val:
        max_val = math.ceil(hi * 10) / 10
    
    hb = ax.hexbin(targets, preds, gridsize=35, cmap=cmap_name, mincnt=1)
    ax.plot([0, max_val], [0, max_val], 'k--', lw=1.5)
    
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(f'True {display_name}', fontsize=11)
    
    # Label Y menyesuaikan Q1 / Q2 dari display_name
    symbol = "$Q_1$" if "Q_1" in display_name else "$Q_2$"
    ax.set_ylabel(f'Predicted {symbol}', fontsize=11)
    
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.set_facecolor('white')
    ax.grid(True, linestyle='--', alpha=0.2)
    
    textstr = '\n'.join((
        r'$\mathrm{RMSE}=%.4f$' % rmse,
        r'$\rho=%.4f$' % rho,
        r'$\tau=%.4f$' % tau,
        r'$R^2=%.4f$' % r2,
    ))
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray')
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', bbox=props)
    
    return hb

def grid_shape(n):
    if n <= 3: return 1, n
    if n == 4: return 2, 2
    return 2, math.ceil(n / 2)

def main():
    P = argparse.ArgumentParser()
    # Default metric diubah ke q1 sesuai permintaan
    P.add_argument("--metric", default="q1", choices=["q1", "q2"])
    P.add_argument("--qubits", nargs="+", default=["4", "5", "6", "7", "8", "Mix"])
    P.add_argument("--base_dir", default="GeneratedCircuits")
    P.add_argument("--tag", default="unified")
    A = P.parse_args()
    
    # Konfigurasi spesifik Q1 atau Q2
    if A.metric == "q1":
        disp_name = "Meyer-Wallach ($Q_1$)"
        cmap_color = "inferno"
    else:
        disp_name = "Scott Order-2 ($Q_2$)"
        cmap_color = "viridis"
        
    root = f"{METRIC_CFG[A.metric]['root']}_qig_fusion"
    
    os.makedirs("a_results_figs", exist_ok=True)
    print(f" Evaluasi FUSION (QIG) {disp_name} unified ({', '.join(A.qubits)})\n")

    valid = [q for q in A.qubits if os.path.exists(f"{root}/qubit-{q}")]
    if not valid:
        print(" Tidak ada model ditemukan. Latih dulu.")
        return

    rows, cols = grid_shape(len(valid))
    fig = plt.figure(figsize=(6.2 * cols, 5 * rows))
    gs = gridspec.GridSpec(rows, cols + 1, width_ratios=[1] * cols + [0.05])
    axes = []
    
    for k in range(len(valid)):
        r, c = divmod(k, cols)
        axes.append(plt.subplot(gs[r, c]))

    all_stats_records = []
    last_hb = None
    
    for idx, q in enumerate(valid):
        print(f" Evaluating Qubit-{q}...")
        g, a, qn, qa, t, tr, te, dims = load(A.metric, q, A.base_dir)
        target_test = t[te]
        
        all_preds = {}
        seed_stats = {}
        
        for s in SEEDS:
            mp = f"{root}/qubit-{q}/a_model_seed{s}.pth"
            if not os.path.exists(mp): 
                continue
            
            m = QIGModel(MArgs("fusion", dims)).to(DEVICE)
            m.load_state_dict(torch.load(mp, map_location=DEVICE, weights_only=True))
            m.eval()
            
            preds = predict(m, g, a, qn, qa, te)
            all_preds[s] = preds
            
            rmse, rho, tau, r2 = compute_stats(target_test, preds)
            seed_stats[s] = dict(rmse=rmse, rho=rho, tau=tau, r2=r2)
            all_stats_records.append(dict(qubit=q, seed=s, rmse=rmse, rho=rho, tau=tau, r2=r2))
            
        if not all_preds:
            print("   tidak ada model, skip")
            continue
            
        # Pilih seed MEDIAN (berdasarkan RMSE)
        rmse_by_seed = {s: seed_stats[s]['rmse'] for s in seed_stats}
        median_rmse = float(np.median(list(rmse_by_seed.values())))
        median_seed = min(rmse_by_seed, key=lambda s: abs(rmse_by_seed[s] - median_rmse))
        
        rmses = [s['rmse'] for s in seed_stats.values()]
        rhos = [s['rho'] for s in seed_stats.values()]
        taus = [s['tau'] for s in seed_stats.values()]
        r2s = [s['r2'] for s in seed_stats.values()]
        
        title = (f"All Circuits 4-8 (median seed={median_seed})" if q == "Mix"
                 else f"{q}-Qubit (median seed={median_seed})")
        
        # Plot dengan seed median menggunakan fungsi plot_hexbin & cmap spesifik
        last_hb = plot_hexbin(axes[idx], target_test, all_preds[median_seed], title, 
                              display_name=disp_name, cmap_name=cmap_color)
        
        # Cetak output statistik persis seperti desain unified
        print(f"   Median seed={median_seed} (RMSE={seed_stats[median_seed]['rmse']:.5f}, "
              f"median RMSE={median_rmse:.5f}) | "
              f"Aggregate(n={len(seed_stats)}): RMSE={np.mean(rmses):.5f}+/-{np.std(rmses):.5f} "
              f"rho={np.mean(rhos):.5f} tau={np.mean(taus):.5f} R2={np.mean(r2s):.5f}")

    if last_hb is not None:
        cax = plt.subplot(gs[:, -1])
        cb = plt.colorbar(last_hb, cax=cax)
        cb.set_label('Number of Circuits', fontsize=10)

    plt.tight_layout()
    out_fig = f"a_results_figs/scatter_fusion_unified_{A.metric}_{A.tag}.png"
    plt.savefig(out_fig, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n Scatter tersimpan: {out_fig}")

    out_csv = f"a_results_figs/scatter_fusion_all_seeds_stats_{A.metric}_{A.tag}.csv"
    if all_stats_records:
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(all_stats_records[0].keys()))
            w.writeheader()
            w.writerows(all_stats_records)
        print(f" Stats CSV tersimpan: {out_csv}")

if __name__ == '__main__': 
    main()