
import os
import sys
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import spearmanr, kendalltau
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_transformer import TransformerPredictor


# CONFIG

SEEDS = list(range(0, 10000, 1000))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
MODEL_DIR = "a_Model_Entanglement_Q1"
OUTPUT_DIR = "a_results_q1"


class EvalModelArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = False  # eval mode no dropout
    dropratio = 0.0


def load_data_for_qubit(qubit_label):
    folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Entanglement"
    
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    with open(os.path.join(folder, 'list_ent.pkl'), 'rb') as f:
        labels_raw = pickle.load(f)
    
    targets = np.array([item[2] for item in labels_raw], dtype=np.float32)
    qubit_arr = np.array([item[0] for item in labels_raw], dtype=np.int32)
    
    qubit_dir = f"{BASE_DIR}/qubit-{qubit_label}"
    with open(os.path.join(qubit_dir, "a_test_indices_q1.pkl"), 'rb') as f:
        test_idx = pickle.load(f)
    
    return graphs, adjs, targets, qubit_arr, test_idx


def predict_with_seed(qubit_label, seed, graphs, adjs, test_idx):
    """Load model dengan seed, predict di test set"""
    model = TransformerPredictor(EvalModelArgs()).to(DEVICE)
    model_path = f"{MODEL_DIR}/qubit-{qubit_label}/a_model_seed{seed}.pth"
    
    if not os.path.exists(model_path):
        return None, None
    
    model.load_state_dict(torch.load(model_path, map_location=DEVICE,
                                      weights_only=True))
    model.eval()
    
    preds = []
    targets = []
    
    with torch.no_grad():
        for i in test_idx:
            ops = torch.tensor(graphs[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            adj = torch.tensor(adjs[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            pred = model(ops, adj).cpu().numpy()[0]
            preds.append(pred)
    
    return np.array(preds)


def predict_all_seeds(qubit_label, graphs, adjs, test_idx):
    """Predict untuk semua 10 seeds, return dict {seed: preds}"""
    all_preds = {}
    for seed in SEEDS:
        preds = predict_with_seed(qubit_label, seed, graphs, adjs, test_idx)
        if preds is not None:
            all_preds[seed] = preds
    return all_preds


def compute_stats(targets, preds):
    """Hitung 4 metric: RMSE, ρ, τ, R²"""
    rmse = np.sqrt(mean_squared_error(targets, preds))
    rho, _ = spearmanr(targets, preds)
    tau, _ = kendalltau(targets, preds)
    r2 = r2_score(targets, preds)
    return rmse, rho, tau, r2


def plot_hexbin(ax, targets, preds, title, max_val=0.8):
    """Plot hexbin scatter dengan stats inset"""
    rmse, rho, tau, r2 = compute_stats(targets, preds)
    
    hb = ax.hexbin(targets, preds, gridsize=35, cmap='inferno', mincnt=1)
    ax.plot([0, max_val], [0, max_val], 'k--', lw=1.5)
    
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('True $Q_1$ (Meyer-Wallach)', fontsize=11)
    ax.set_ylabel('Predicted $Q_1$', fontsize=11)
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


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(" Evaluasi MW (Q₁) — audit-aligned\n")
    
    # Mode 1: Per-qubit + Mix scatter (best seed)
    qubit_labels = ["4", "5", "6", "Mix"]
    
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 3, width_ratios=[1, 1, 0.05])
    axes = [plt.subplot(gs[0, 0]), plt.subplot(gs[0, 1]),
            plt.subplot(gs[1, 0]), plt.subplot(gs[1, 1])]
    
    all_stats_records = []
    last_hb = None
    
    for idx, q in enumerate(qubit_labels):
        print(f" Evaluating Qubit-{q}...")
        
        graphs, adjs, targets, qubit_arr, test_idx = load_data_for_qubit(q)
        target_test = targets[test_idx]
        
        # Predict dengan semua seeds
        all_preds_dict = predict_all_seeds(q, graphs, adjs, test_idx)
        
        if not all_preds_dict:
            print(f"   ⚠️ No models found, skip")
            continue
        
        # Stats per seed
        seed_stats = {}
        for seed, preds in all_preds_dict.items():
            rmse, rho, tau, r2 = compute_stats(target_test, preds)
            seed_stats[seed] = {'rmse': rmse, 'rho': rho, 'tau': tau, 'r2': r2}
            all_stats_records.append({
                'qubit': q, 'seed': seed,
                'rmse': rmse, 'rho': rho, 'tau': tau, 'r2': r2
            })
        
        # Pilih best seed (lowest RMSE)
        best_seed = min(seed_stats.keys(), key=lambda s: seed_stats[s]['rmse'])
        best_preds = all_preds_dict[best_seed]
        
        # Aggregate stats
        rmses = [s['rmse'] for s in seed_stats.values()]
        rhos = [s['rho'] for s in seed_stats.values()]
        taus = [s['tau'] for s in seed_stats.values()]
        r2s = [s['r2'] for s in seed_stats.values()]
        
        title = f"{q}-Qubit (best seed={best_seed})" if q != "Mix" else f"All Circuits (best seed={best_seed})"
        last_hb = plot_hexbin(axes[idx], target_test, best_preds, title)
        
        print(f"   Best seed: {best_seed} (RMSE={seed_stats[best_seed]['rmse']:.5f})")
        print(f"   Aggregate (10 seeds):")
        print(f"     RMSE = {np.mean(rmses):.5f} ± {np.std(rmses):.5f}")
        print(f"     ρ    = {np.mean(rhos):.5f} ± {np.std(rhos):.5f}")
        print(f"     τ    = {np.mean(taus):.5f} ± {np.std(taus):.5f}")
        print(f"     R²   = {np.mean(r2s):.5f} ± {np.std(r2s):.5f}")
    
    # Colorbar
    if last_hb is not None:
        cax = plt.subplot(gs[:, 2])
        cb = plt.colorbar(last_hb, cax=cax)
        cb.set_label('Number of Circuits', fontsize=10)
    
    plt.tight_layout()
    output_file = os.path.join(OUTPUT_DIR, "a_q1_scatter_all_qubits.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n Scatter plot saved: {output_file}")
    
    # Save all stats CSV
    csv_path = os.path.join(OUTPUT_DIR, "a_q1_all_seeds_stats.csv")
    if all_stats_records:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_stats_records[0].keys())
            writer.writeheader()
            writer.writerows(all_stats_records)
        print(f" Stats CSV saved: {csv_path}")


if __name__ == '__main__':
    main()