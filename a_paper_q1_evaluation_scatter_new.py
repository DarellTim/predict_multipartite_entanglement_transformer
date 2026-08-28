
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
    """Load model for a given seed, predict on test set. Return preds array or None."""
    model_path = f"{MODEL_DIR}/qubit-{qubit_label}/a_model_seed{seed}.pth"
    if not os.path.exists(model_path):
        return None

    model = TransformerPredictor(EvalModelArgs()).to(DEVICE)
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
    """Predict for all 10 seeds, return dict {seed: preds}."""
    all_preds = {}
    for seed in SEEDS:
        preds = predict_with_seed(qubit_label, seed, graphs, adjs, test_idx)
        if preds is not None:
            all_preds[seed] = preds
    return all_preds


def compute_stats(targets, preds):
    """RMSE, rho, tau, R^2."""
    rmse = np.sqrt(mean_squared_error(targets, preds))
    rho, _ = spearmanr(targets, preds)
    tau, _ = kendalltau(targets, preds)
    r2 = r2_score(targets, preds)
    return rmse, rho, tau, r2


def plot_hexbin(ax, targets, preds, title, agg, max_val=0.8):
    """Hexbin scatter (median-seed points) with inset = 10-seed mean +/- std."""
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
        r'$\mathrm{RMSE}=%.4f\pm%.4f$' % agg['rmse'],
        r'$\rho=%.4f\pm%.4f$' % agg['rho'],
        r'$\tau=%.4f\pm%.4f$' % agg['tau'],
        r'$R^2=%.4f\pm%.4f$' % agg['r2'],
    ))
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray')
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=8.5,
            verticalalignment='top', bbox=props)
    return hb


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(" Evaluasi MW (Q1) — median-seed, 10-seed mean +/- std\n")

    qubit_labels = ["4", "5", "6", "Mix"]

    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 3, width_ratios=[1, 1, 0.05])
    axes = [plt.subplot(gs[0, 0]), plt.subplot(gs[0, 1]),
            plt.subplot(gs[1, 0]), plt.subplot(gs[1, 1])]

    all_stats_records = []   # per-seed rows (for a_q1_all_seeds_stats.csv)
    summary_records = []     # one row per dataset (for Table 2)
    last_hb = None

    for idx, q in enumerate(qubit_labels):
        print(f" Evaluating Qubit-{q}...")

        graphs, adjs, targets, qubit_arr, test_idx = load_data_for_qubit(q)
        target_test = targets[test_idx]

        all_preds_dict = predict_all_seeds(q, graphs, adjs, test_idx)
        if not all_preds_dict:
            print("   No models found, skip")
            continue

        # per-seed stats
        seed_stats = {}
        for seed, preds in all_preds_dict.items():
            rmse, rho, tau, r2 = compute_stats(target_test, preds)
            seed_stats[seed] = {'rmse': rmse, 'rho': rho, 'tau': tau, 'r2': r2}
            all_stats_records.append({'qubit': q, 'seed': seed,
                                      'rmse': rmse, 'rho': rho, 'tau': tau, 'r2': r2})

        rmses = np.array([s['rmse'] for s in seed_stats.values()])
        rhos = np.array([s['rho'] for s in seed_stats.values()])
        taus = np.array([s['tau'] for s in seed_stats.values()])
        r2s = np.array([s['r2'] for s in seed_stats.values()])

        # --- MEDIAN seed selection (representative, not optimistic) ---
        median_rmse = np.median(rmses)
        median_seed = min(seed_stats.keys(),
                          key=lambda s: abs(seed_stats[s]['rmse'] - median_rmse))
        median_preds = all_preds_dict[median_seed]

        # aggregate (10-seed) stats for the inset
        agg = {
            'rmse': (float(rmses.mean()), float(rmses.std())),
            'rho':  (float(rhos.mean()),  float(rhos.std())),
            'tau':  (float(taus.mean()),  float(taus.std())),
            'r2':   (float(r2s.mean()),   float(r2s.std())),
        }

        title = (f"{q}-Qubit (median seed={median_seed})" if q != "Mix"
                 else f"All Circuits (median seed={median_seed})")
        last_hb = plot_hexbin(axes[idx], target_test, median_preds, title, agg)

        # summary row for Table 2
        summary_records.append({
            'dataset': f"{q}-qubit" if q != "Mix" else "Mix",
            'metric': 'Q1',
            'best': float(rmses.min()),
            'mean': agg['rmse'][0],
            'std': agg['rmse'][1],
            'range': float(rmses.max() - rmses.min()),
            'rho_mean': agg['rho'][0], 'rho_std': agg['rho'][1],
            'tau_mean': agg['tau'][0], 'tau_std': agg['tau'][1],
        })

        print(f"   Median seed: {median_seed} (RMSE={seed_stats[median_seed]['rmse']:.5f})")
        print(f"   10-seed: RMSE {agg['rmse'][0]:.5f} +/- {agg['rmse'][1]:.5f} | "
              f"best {rmses.min():.5f} | range {rmses.max()-rmses.min():.5f} | "
              f"rho {agg['rho'][0]:.4f} | tau {agg['tau'][0]:.4f}")

    if last_hb is not None:
        cax = plt.subplot(gs[:, 2])
        cb = plt.colorbar(last_hb, cax=cax)
        cb.set_label('Number of Circuits', fontsize=10)

    plt.tight_layout()
    out_png = os.path.join(OUTPUT_DIR, "a_q1_scatter_all_qubits.png")
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n Scatter saved: {out_png}")

    # per-seed CSV
    if all_stats_records:
        csv_path = os.path.join(OUTPUT_DIR, "a_q1_all_seeds_stats.csv")
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=all_stats_records[0].keys())
            w.writeheader()
            w.writerows(all_stats_records)
        print(f" Per-seed CSV saved: {csv_path}")

    # Table-2 summary CSV
    if summary_records:
        sum_path = os.path.join(OUTPUT_DIR, "a_q1_table2_summary.csv")
        with open(sum_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=summary_records[0].keys())
            w.writeheader()
            w.writerows(summary_records)
        print(f" Table-2 summary CSV saved: {sum_path}")


if __name__ == '__main__':
    main()