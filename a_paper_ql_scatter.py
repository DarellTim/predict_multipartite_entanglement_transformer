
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


SEEDS = list(range(0, 10000, 1000))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
MODEL_DIR = "a_Model_Lentropy_QL"
OUTPUT_DIR = "a_results_qL"

METRIC = 'qL'
GRAPH_FOLDER = 'Graph_Scott2'
LABEL_FILE = 'list_lentropy.pkl'
DISPLAY_NAME = r'L-entropy ($Q_L$)'
QUBITS = ["4", "5", "6", "Mix"]


class EvalModelArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = False
    dropratio = 0.0


def load_data_for_qubit(qubit_label):
    folder = f"{BASE_DIR}/qubit-{qubit_label}/{GRAPH_FOLDER}"

    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    with open(os.path.join(folder, LABEL_FILE), 'rb') as f:
        labels_raw = pickle.load(f)

    targets = np.array([item[2] for item in labels_raw], dtype=np.float32)

    qubit_dir = f"{BASE_DIR}/qubit-{qubit_label}"
    with open(os.path.join(qubit_dir, f"a_test_indices_{METRIC}.pkl"), 'rb') as f:
        test_idx = pickle.load(f)

    return graphs, adjs, targets, test_idx


def predict_with_seed(qubit_label, seed, graphs, adjs, test_idx):
    model = TransformerPredictor(EvalModelArgs()).to(DEVICE)
    model_path = f"{MODEL_DIR}/qubit-{qubit_label}/a_model_seed{seed}.pth"

    if not os.path.exists(model_path):
        return None

    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()

    preds = []
    with torch.no_grad():
        for i in test_idx:
            ops = torch.tensor(graphs[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            adj = torch.tensor(adjs[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            pred = model(ops, adj).cpu().numpy()[0]
            preds.append(pred)

    return np.array(preds)


def predict_all_seeds(qubit_label, graphs, adjs, test_idx):
    all_preds = {}
    for seed in SEEDS:
        preds = predict_with_seed(qubit_label, seed, graphs, adjs, test_idx)
        if preds is not None:
            all_preds[seed] = preds
    return all_preds


def compute_stats(targets, preds):
    rmse = np.sqrt(mean_squared_error(targets, preds))
    rho, _ = spearmanr(targets, preds)
    tau, _ = kendalltau(targets, preds)
    r2 = r2_score(targets, preds)
    return rmse, rho, tau, r2


def plot_hexbin(ax, targets, preds, title, max_val=0.5):
    """
    Hexbin scatter dengan diagonal reference.
    
    Penting:
    - cmap='viridis' (konsisten dengan figure Q1 paper Anda).
    - bins='log' supaya hexagon dengan count rendah tetap visible
      (qL Anda right-skewed: mayoritas circuit di 0-0.1, tail di 0.3+).
    - max_val=0.5 disesuaikan dengan range qL realistis (max ~0.44).
    """
    rmse, rho, tau, r2 = compute_stats(targets, preds)

    hb = ax.hexbin(targets, preds, gridsize=35, cmap='viridis',
                   mincnt=1, bins='log')
    ax.plot([0, max_val], [0, max_val], 'k--', lw=1.5)

    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(f'True {DISPLAY_NAME}', fontsize=11)
    ax.set_ylabel(f'Predicted $Q_L$', fontsize=11)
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
    print(f" Evaluasi {DISPLAY_NAME} — audit-aligned\n")

    valid_qubits = [q for q in QUBITS
                    if os.path.exists(f"{MODEL_DIR}/qubit-{q}")]

    n_panels = len(valid_qubits)
    if n_panels == 4:
        rows, cols = 2, 2
    elif n_panels == 3:
        rows, cols = 1, 3
    else:
        rows, cols = 1, n_panels

    fig = plt.figure(figsize=(7*cols, 5*rows))
    gs = gridspec.GridSpec(rows, cols + 1, width_ratios=[1]*cols + [0.05])
    axes = []
    for i in range(rows):
        for j in range(cols):
            axes.append(plt.subplot(gs[i, j]))

    all_stats_records = []
    last_hb = None

    for idx, q in enumerate(valid_qubits):
        print(f" Evaluating Qubit-{q}...")
        graphs, adjs, targets, test_idx = load_data_for_qubit(q)
        target_test = targets[test_idx]

        all_preds_dict = predict_all_seeds(q, graphs, adjs, test_idx)
        if not all_preds_dict:
            print(f"  No models, skip")
            continue

        seed_stats = {}
        for seed, preds in all_preds_dict.items():
            rmse, rho, tau, r2 = compute_stats(target_test, preds)
            seed_stats[seed] = {'rmse': rmse, 'rho': rho, 'tau': tau, 'r2': r2}
            all_stats_records.append({
                'qubit': q, 'seed': seed,
                'rmse': rmse, 'rho': rho, 'tau': tau, 'r2': r2
            })

        best_seed = min(seed_stats.keys(), key=lambda s: seed_stats[s]['rmse'])
        best_preds = all_preds_dict[best_seed]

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

    if last_hb is not None:
        cax = plt.subplot(gs[:, -1])
        cb = plt.colorbar(last_hb, cax=cax)
        cb.set_label('Number of Circuits (log scale)', fontsize=10)

    plt.tight_layout()
    output_file = os.path.join(OUTPUT_DIR, f"a_{METRIC}_scatter_all_qubits.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n Scatter saved: {output_file}")

    csv_path = os.path.join(OUTPUT_DIR, f"a_{METRIC}_all_seeds_stats.csv")
    if all_stats_records:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_stats_records[0].keys())
            writer.writeheader()
            writer.writerows(all_stats_records)
        print(f" Stats CSV saved: {csv_path}")


if __name__ == '__main__':
    main()