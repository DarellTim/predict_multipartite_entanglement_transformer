
import os
import sys
import math
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import spearmanr, kendalltau
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q78_config as _cfg
from q78_model_transformer import TransformerPredictor

SEEDS = list(range(0, 10000, 1000))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = _cfg.BASE_DIR
MODEL_DIR = _cfg.MODEL_Q1_ROOT
OUTPUT_DIR = _cfg.RESULTS_Q1
METRIC = 'q1'
GRAPH_FOLDER = 'Graph_Entanglement'
LABEL_FILE = 'list_ent.pkl'
DISPLAY_NAME = 'Meyer-Wallach ($Q_1$)'
CMAP = 'inferno'
# urutan panel; "Mix" terakhir
QUBITS = ["4", "5", "6", "7", "8", "Mix"]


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
            ops = torch.tensor(np.asarray(graphs[i]), dtype=torch.float32).unsqueeze(0).to(DEVICE)
            adj = torch.tensor(np.asarray(adjs[i]), dtype=torch.float32).unsqueeze(0).to(DEVICE)
            preds.append(model(ops, adj).cpu().numpy()[0])
    return np.array(preds)


def predict_all_seeds(qubit_label, graphs, adjs, test_idx):
    out = {}
    for seed in SEEDS:
        p = predict_with_seed(qubit_label, seed, graphs, adjs, test_idx)
        if p is not None:
            out[seed] = p
    return out


def compute_stats(targets, preds):
    rmse = np.sqrt(mean_squared_error(targets, preds))
    rho, _ = spearmanr(targets, preds)
    tau, _ = kendalltau(targets, preds)
    r2 = r2_score(targets, preds)
    return rmse, rho, tau, r2


def plot_hexbin(ax, targets, preds, title, max_val=0.8):
    rmse, rho, tau, r2 = compute_stats(targets, preds)
    hi = max(float(np.max(targets)), float(np.max(preds)))
    if hi > max_val:
        max_val = math.ceil(hi * 10) / 10
    hb = ax.hexbin(targets, preds, gridsize=35, cmap=CMAP, mincnt=1)
    ax.plot([0, max_val], [0, max_val], 'k--', lw=1.5)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(f'True {DISPLAY_NAME}', fontsize=11)
    ax.set_ylabel(r'Predicted $Q_1$', fontsize=11)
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
    if n <= 3:
        return 1, n
    if n == 4:
        return 2, 2
    return 2, math.ceil(n / 2)  # 5->2x3, 6->2x3


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f" Evaluasi {DISPLAY_NAME} unified (4..8 + Mix)\n")

    valid = [q for q in QUBITS if os.path.exists(f"{MODEL_DIR}/qubit-{q}")]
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
        graphs, adjs, targets, test_idx = load_data_for_qubit(q)
        target_test = targets[test_idx]
        all_preds = predict_all_seeds(q, graphs, adjs, test_idx)
        if not all_preds:
            print("   tidak ada model, skip")
            continue
        seed_stats = {}
        for seed, preds in all_preds.items():
            rmse, rho, tau, r2 = compute_stats(target_test, preds)
            seed_stats[seed] = dict(rmse=rmse, rho=rho, tau=tau, r2=r2)
            all_stats_records.append(dict(qubit=q, seed=seed, rmse=rmse, rho=rho, tau=tau, r2=r2))
        # Pilih seed MEDIAN (RMSE) sebagai representasi tipikal, BUKAN best (cherry-pick).
        # Jumlah seed genap -> ambil seed yang RMSE-nya paling dekat ke nilai median.
        rmse_by_seed = {s: seed_stats[s]['rmse'] for s in seed_stats}
        median_rmse = float(np.median(list(rmse_by_seed.values())))
        median_seed = min(rmse_by_seed, key=lambda s: abs(rmse_by_seed[s] - median_rmse))
        rmses = [s['rmse'] for s in seed_stats.values()]
        rhos = [s['rho'] for s in seed_stats.values()]
        taus = [s['tau'] for s in seed_stats.values()]
        r2s = [s['r2'] for s in seed_stats.values()]
        title = (f"All Circuits 4-8 (median seed={median_seed})" if q == "Mix"
                 else f"{q}-Qubit (median seed={median_seed})")
        last_hb = plot_hexbin(axes[idx], target_test, all_preds[median_seed], title)
        print(f"   Median seed={median_seed} (RMSE={seed_stats[median_seed]['rmse']:.5f}, "
              f"median RMSE={median_rmse:.5f}) | "
              f"Aggregate(n={len(seed_stats)}): RMSE={np.mean(rmses):.5f}+/-{np.std(rmses):.5f} "
              f"rho={np.mean(rhos):.5f} tau={np.mean(taus):.5f} R2={np.mean(r2s):.5f}")

    if last_hb is not None:
        cax = plt.subplot(gs[:, -1])
        cb = plt.colorbar(last_hb, cax=cax)
        cb.set_label('Number of Circuits', fontsize=10)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "a_q1_scatter_unified.png")
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n Scatter tersimpan: {out}")

    csv_path = os.path.join(OUTPUT_DIR, "a_q1_all_seeds_stats_unified.csv")
    if all_stats_records:
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(all_stats_records[0].keys()))
            w.writeheader()
            w.writerows(all_stats_records)
        print(f" Stats CSV: {csv_path}")


if __name__ == '__main__':
    main()