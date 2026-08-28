
import os
import sys
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import r2_score
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_transformer import TransformerPredictor


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
OUTPUT_DIR = "a_results_saturation"
SEEDS = list(range(0, 10000, 1000))


METRIC_COLORMAPS = {
    'Q1': 'inferno',      # warm (black→red→orange→yellow)
    'Q2': 'viridis',      # cool (purple→blue→green→yellow)
}

METRIC_LABELS = {
    'Q1': 'Meyer–Wallach $Q_1$',
    'Q2': 'Scott Order-2 $Q_2$',
}


class EvalArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = False
    dropratio = 0.0


class TransformerPredictorHardtanh(nn.Module):
    """Anti-saturation version untuk loading"""
    def __init__(self, arg):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=arg.hidden_dim, nhead=arg.nhead, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=arg.num_layers
        )
        self.gate_embedding = nn.Linear(10, arg.hidden_dim, bias=False)
        self.positional_mlp = nn.Linear(41, arg.hidden_dim)
        self.fc1 = nn.Linear(arg.hidden_dim, 1)
        self.drop = nn.Dropout(p=0.0)
        self.fc2 = nn.Linear(41, 1)

    def forward(self, ops, adj):
        ops = ops.float()
        adj = adj.float()
        operational = self.gate_embedding(ops)
        positional = self.positional_mlp(adj)
        input_feature = operational + positional
        output_feature = self.transformer_encoder(input_feature)
        out = self.fc1(output_feature)
        out = self.drop(out)
        out = out.view(out.size(0), -1)
        out = F.leaky_relu(out, negative_slope=0.01)
        out = self.fc2(out)
        out = out.view(-1)
        out = torch.clamp(out, min=0.0, max=1.0)
        return out


def load_data(qubit_label, metric):
    if metric == 'Q1':
        folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Entanglement"
        label_file = 'list_ent.pkl'
        baseline_dir = f"a_Model_Entanglement_Q1/qubit-{qubit_label}"
        metric_idx = 'q1'
    else:
        folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Scott2"
        label_file = 'list_scott2.pkl'
        baseline_dir = f"a_Model_Scott2_Q2/qubit-{qubit_label}"
        metric_idx = 'q2'
    
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    with open(os.path.join(folder, label_file), 'rb') as f:
        labels = pickle.load(f)
    
    targets = np.array([item[2] for item in labels], dtype=np.float32)
    
    qubit_dir = f"{BASE_DIR}/qubit-{qubit_label}"
    test_idx_path = os.path.join(qubit_dir, f"a_test_indices_{metric_idx}.pkl")
    with open(test_idx_path, 'rb') as f:
        test_idx = pickle.load(f)
    
    return graphs, adjs, targets, test_idx, baseline_dir


def predict_with_model(model, graphs, adjs, indices):
    """Forward pass for all test indices"""
    preds = []
    model.eval()
    with torch.no_grad():
        for i in indices:
            ops = torch.tensor(graphs[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            adj = torch.tensor(adjs[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            pred = model(ops, adj).cpu().numpy()[0]
            preds.append(pred)
    return np.array(preds)


def aggregate_predictions(graphs, adjs, indices, model_dir, prefix='a_'):
    """Aggregate predictions across 10 seeds"""
    all_preds = []
    
    for seed in SEEDS:
        if prefix == 'antisat_':
            model_path = os.path.join(model_dir, f"antisat_model_seed{seed}.pth")
            ModelClass = TransformerPredictorHardtanh
        else:
            model_path = os.path.join(model_dir, f"a_model_seed{seed}.pth")
            ModelClass = TransformerPredictor
        
        if not os.path.exists(model_path):
            continue
        
        model = ModelClass(EvalArgs()).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE,
                                          weights_only=True))
        model.eval()
        
        preds = predict_with_model(model, graphs, adjs, indices)
        all_preds.append(preds)
    
    if not all_preds:
        return None, None
    
    all_preds = np.array(all_preds)
    return all_preds.mean(axis=0), all_preds.std(axis=0)


def compute_metrics(true, pred):
    """RMSE, Spearman, Kendall, R²"""
    rmse = np.sqrt(np.mean((pred - true) ** 2))
    rho, _ = spearmanr(true, pred)
    tau, _ = kendalltau(true, pred)
    r2 = r2_score(true, pred)
    return rmse, rho, tau, r2


def plot_comparison(qubit_label, metric, baseline_pred, antisat_pred, true,
                    baseline_metrics, antisat_metrics, save_dir):
    """4-panel: baseline scatter | antisat scatter | bias | RMSE per bin"""
    cmap = METRIC_COLORMAPS[metric]
    label = METRIC_LABELS[metric]
    
    fig = plt.figure(figsize=(15, 13))
    gs = GridSpec(2, 2, hspace=0.35, wspace=0.30)
    
    ax1 = fig.add_subplot(gs[0, 0])
    hb1 = ax1.hexbin(true, baseline_pred, gridsize=40, cmap=cmap, mincnt=1)
    ax1.plot([0, 0.7], [0, 0.7], 'k--', lw=1.5)
    rmse1, rho1, tau1, r2_1 = baseline_metrics
    ax1.text(0.05, 0.95,
             f'RMSE = {rmse1:.4f}\n$\\rho$ = {rho1:.4f}\n$\\tau$ = {tau1:.4f}\n$R^2$ = {r2_1:.4f}',
             transform=ax1.transAxes, fontsize=10, va='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
    ax1.set_xlim(0, 0.7)
    ax1.set_ylim(0, 0.7)
    ax1.set_xlabel(f'True {label}', fontsize=11, fontweight='bold')
    ax1.set_ylabel(f'Predicted {label}', fontsize=11, fontweight='bold')
    ax1.set_title(f'(a) Baseline (Sigmoid + MSE)', fontsize=12, fontweight='bold')
    plt.colorbar(hb1, ax=ax1, label='Count')
    
    ax2 = fig.add_subplot(gs[0, 1])
    hb2 = ax2.hexbin(true, antisat_pred, gridsize=40, cmap=cmap, mincnt=1)
    ax2.plot([0, 0.7], [0, 0.7], 'k--', lw=1.5)
    rmse2, rho2, tau2, r2_2 = antisat_metrics
    ax2.text(0.05, 0.95,
             f'RMSE = {rmse2:.4f}\n$\\rho$ = {rho2:.4f}\n$\\tau$ = {tau2:.4f}\n$R^2$ = {r2_2:.4f}',
             transform=ax2.transAxes, fontsize=10, va='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
    ax2.set_xlim(0, 0.7)
    ax2.set_ylim(0, 0.7)
    ax2.set_xlabel(f'True {label}', fontsize=11, fontweight='bold')
    ax2.set_ylabel(f'Predicted {label}', fontsize=11, fontweight='bold')
    ax2.set_title(f'(b) Anti-Saturation (Hardtanh + Huber + Weighted)',
                  fontsize=12, fontweight='bold')
    plt.colorbar(hb2, ax=ax2, label='Count')
    
    ax3 = fig.add_subplot(gs[1, 0])
    bins = [0, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    bin_centers = []
    biases_base = []
    biases_anti = []
    counts = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i+1]
        mask = (true >= lo) & (true < hi)
        if mask.sum() < 3:
            continue
        bin_centers.append((lo + hi) / 2)
        biases_base.append((baseline_pred[mask] - true[mask]).mean())
        biases_anti.append((antisat_pred[mask] - true[mask]).mean())
        counts.append(mask.sum())
    
    x = np.arange(len(bin_centers))
    width = 0.35
    ax3.bar(x - width/2, biases_base, width, label='Baseline (Sigmoid)',
            color='#D62728', alpha=0.85, edgecolor='black')
    ax3.bar(x + width/2, biases_anti, width, label='Anti-Saturation',
            color='#2CA02C', alpha=0.85, edgecolor='black')
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f'{c:.2f}' for c in bin_centers], rotation=45)
    ax3.set_xlabel(f'True {label} (bin center)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Prediction Bias (pred - true)', fontsize=11, fontweight='bold')
    ax3.set_title(f'(c) Bias per Bin — Anti-Sat reduces under-prediction',
                  fontsize=12, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, linestyle='--', alpha=0.3, axis='y')
    
    ax4 = fig.add_subplot(gs[1, 1])
    rmses_base = []
    rmses_anti = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i+1]
        mask = (true >= lo) & (true < hi)
        if mask.sum() < 3:
            continue
        rmses_base.append(np.sqrt(np.mean((baseline_pred[mask] - true[mask]) ** 2)))
        rmses_anti.append(np.sqrt(np.mean((antisat_pred[mask] - true[mask]) ** 2)))
    
    ax4.bar(x - width/2, rmses_base, width, label='Baseline',
            color='#D62728', alpha=0.85, edgecolor='black')
    ax4.bar(x + width/2, rmses_anti, width, label='Anti-Saturation',
            color='#2CA02C', alpha=0.85, edgecolor='black')
    ax4.set_xticks(x)
    ax4.set_xticklabels([f'{c:.2f}' for c in bin_centers], rotation=45)
    ax4.set_xlabel(f'True {label} (bin center)', fontsize=11, fontweight='bold')
    ax4.set_ylabel('RMSE', fontsize=11, fontweight='bold')
    ax4.set_title(f'(d) RMSE per Bin — Anti-Sat improves tail', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, linestyle='--', alpha=0.3, axis='y')
    
    fig.suptitle(f'Saturation Fix Results — Qubit-{qubit_label} {label}',
                 fontsize=14, fontweight='bold', y=0.99)
    
    save_path = f"{save_dir}/a_compare_baseline_vs_antisat_qubit{qubit_label}_{metric}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Comparison plot: {save_path}")


def plot_best_scatter_per_qubit(qubit_label, metric, antisat_pred, true,
                                 antisat_metrics, save_dir):
    """Single best scatter plot dengan colormap differentiation"""
    cmap = METRIC_COLORMAPS[metric]
    label = METRIC_LABELS[metric]
    
    fig, ax = plt.subplots(figsize=(8, 7))
    
    hb = ax.hexbin(true, antisat_pred, gridsize=45, cmap=cmap, mincnt=1)
    ax.plot([0, 0.7], [0, 0.7], 'k--', lw=1.5, label='Identity (perfect prediction)')
    
    rmse, rho, tau, r2 = antisat_metrics
    info_text = (f'RMSE = {rmse:.4f}\n'
                 f'Spearman $\\rho$ = {rho:.4f}\n'
                 f'Kendall $\\tau$ = {tau:.4f}\n'
                 f'$R^2$ = {r2:.4f}\n'
                 f'N = {len(true)}')
    ax.text(0.05, 0.95, info_text, transform=ax.transAxes, fontsize=11,
            va='top', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                      edgecolor='black', alpha=0.9))
    
    ax.set_xlim(0, max(0.7, true.max() + 0.05))
    ax.set_ylim(0, max(0.7, antisat_pred.max() + 0.05))
    ax.set_xlabel(f'True {label}', fontsize=13, fontweight='bold')
    ax.set_ylabel(f'Predicted {label}', fontsize=13, fontweight='bold')
    ax.set_title(f'{qubit_label}-Qubit: Predicted vs True {label}\n'
                 f'(10-seed mean, anti-saturation model)',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.set_aspect('equal')
    
    cb = plt.colorbar(hb, ax=ax, label='Number of circuits')
    cb.ax.tick_params(labelsize=10)
    
    plt.tight_layout()
    save_path = f"{save_dir}/a_BEST_scatter_qubit{qubit_label}_{metric}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  BEST scatter: {save_path}")


def plot_paper_figure_4panel(metric, all_results, save_dir):

    cmap = METRIC_COLORMAPS[metric]
    label = METRIC_LABELS[metric]
    
    qubit_order = ['4', '5', '6', 'Mix']
    qubit_titles = {'4': '4-Qubit', '5': '5-Qubit', '6': '6-Qubit', 'Mix': 'All Circuits (Mix)'}
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 13))
    axes = axes.flatten()
    
    for idx, q in enumerate(qubit_order):
        ax = axes[idx]
        
        if q not in all_results:
            ax.text(0.5, 0.5, f'No data for qubit-{q}',
                    transform=ax.transAxes, ha='center', va='center', fontsize=12)
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        
        result = all_results[q]
        true = result['true']
        pred = result['antisat_pred']
        rmse, rho, tau, r2 = result['antisat_metrics']
        
        hb = ax.hexbin(true, pred, gridsize=40, cmap=cmap, mincnt=1)
        ax.plot([0, 0.7], [0, 0.7], 'k--', lw=1.5)
        
        info_text = (f'RMSE = {rmse:.4f}\n'
                     f'$\\rho$ = {rho:.4f}\n'
                     f'$\\tau$ = {tau:.4f}\n'
                     f'$R^2$ = {r2:.4f}')
        ax.text(0.05, 0.95, info_text, transform=ax.transAxes, fontsize=10,
                va='top', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                          edgecolor='black', alpha=0.9))
        
        ax.set_xlim(0, 0.75)
        ax.set_ylim(0, 0.75)
        ax.set_xlabel(f'True {label}', fontsize=11, fontweight='bold')
        ax.set_ylabel(f'Predicted {label}', fontsize=11, fontweight='bold')
        ax.set_title(f'{qubit_titles[q]}', fontsize=12, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.set_aspect('equal')
        plt.colorbar(hb, ax=ax)
    
    fig.suptitle(f'Predicted vs True {label} — Anti-Saturation Model (10-seed mean)',
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    save_path = f"{save_dir}/a_PAPER_FIGURE_{metric}_4panel.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n  PAPER FIGURE saved: {save_path}")


def evaluate_one(qubit_label, metric):
    print(f"\n{'='*70}")
    print(f" EVALUATING — Qubit-{qubit_label} {metric}")
    print(f"{'='*70}")
    
    graphs, adjs, targets, test_idx, baseline_dir = load_data(qubit_label, metric)
    test_targets = targets[test_idx]
    
    # Aggregate predictions: BASELINE
    print("\n Loading BASELINE models (sigmoid)...")
    baseline_pred, _ = aggregate_predictions(graphs, adjs, test_idx, baseline_dir, prefix='a_')
    
    if baseline_pred is None:
        print("   No baseline models found!")
        return None
    
    # Aggregate predictions: ANTI-SATURATION
    print(" Loading ANTI-SATURATION models (hardtanh)...")
    antisat_pred, _ = aggregate_predictions(graphs, adjs, test_idx, baseline_dir, prefix='antisat_')
    
    if antisat_pred is None:
        print("   No anti-saturation models found!")
        print(f"     Run: python a_train_anti_saturation.py --qubit {qubit_label} --metric {metric}")
        return None
    
    # Compute metrics
    baseline_metrics = compute_metrics(test_targets, baseline_pred)
    antisat_metrics = compute_metrics(test_targets, antisat_pred)
    
    # Print summary
    print(f"\n PERFORMANCE COMPARISON:")
    print(f"  {'':25s} {'Baseline':>12} {'Anti-Sat':>12} {'Δ (improve)':>14}")
    metrics_names = ['RMSE', 'Spearman ρ', 'Kendall τ', 'R²']
    for name, b, a in zip(metrics_names, baseline_metrics, antisat_metrics):
        if name == 'RMSE':
            delta = (b - a) / b * 100  # lower is better
            print(f"  {name:25s} {b:>12.5f} {a:>12.5f} {delta:>+13.1f}%")
        else:
            delta = (a - b) / abs(b) * 100  # higher is better
            print(f"  {name:25s} {b:>12.5f} {a:>12.5f} {delta:>+13.1f}%")
    
    
    bins_high = (test_targets >= 0.55)
    if bins_high.sum() > 5:
        bias_base = (baseline_pred[bins_high] - test_targets[bins_high]).mean()
        bias_anti = (antisat_pred[bins_high] - test_targets[bins_high]).mean()
        print(f"\n HIGH-{metric} REGIME (>0.55, n={bins_high.sum()}):")
        print(f"  Baseline bias: {bias_base:+.4f} (under-prediction)")
        print(f"  Anti-sat bias: {bias_anti:+.4f}")
        print(f"  Improvement: {(bias_base - bias_anti):.4f} reduction in negative bias")
    
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plot_comparison(qubit_label, metric, baseline_pred, antisat_pred, test_targets,
                    baseline_metrics, antisat_metrics, OUTPUT_DIR)
    plot_best_scatter_per_qubit(qubit_label, metric, antisat_pred, test_targets,
                                  antisat_metrics, OUTPUT_DIR)
    
    return {
        'qubit': qubit_label,
        'metric': metric,
        'true': test_targets,
        'baseline_pred': baseline_pred,
        'antisat_pred': antisat_pred,
        'baseline_metrics': baseline_metrics,
        'antisat_metrics': antisat_metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qubit", type=str, default="6",
                        choices=["4", "5", "6", "Mix", "all"])
    parser.add_argument("--metric", type=str, default="Q1",
                        choices=["Q1", "Q2", "both"])
    args = parser.parse_args()
    
    qubits = ["4", "5", "6", "Mix"] if args.qubit == "all" else [args.qubit]
    metrics = ["Q1", "Q2"] if args.metric == "both" else [args.metric]
    
    all_results = {}
    for m in metrics:
        all_results[m] = {}
        for q in qubits:
            try:
                r = evaluate_one(q, m)
                if r:
                    all_results[m][q] = r
            except Exception as e:
                print(f"\n Error for qubit-{q} {m}: {e}")
                import traceback
                traceback.print_exc()
    

    for m in metrics:
        if len(all_results[m]) >= 2:
            print(f"\n{'='*70}")
            print(f" GENERATING PAPER FIGURE for {m}")
            print(f"{'='*70}")
            plot_paper_figure_4panel(m, all_results[m], OUTPUT_DIR)
    
    print(f"\n\n{'='*70}")
    print(f" OVERALL EVALUATION SUMMARY")
    print(f"{'='*70}")
    print(f"\n  {'Config':<15} {'Baseline RMSE':>15} {'Anti-Sat RMSE':>15} {'Improve':>10}")
    print(f"  " + "-"*60)
    for m in metrics:
        for q, r in all_results[m].items():
            b_rmse = r['baseline_metrics'][0]
            a_rmse = r['antisat_metrics'][0]
            imp = (b_rmse - a_rmse) / b_rmse * 100
            print(f"  Qubit-{q} {m:<6} {b_rmse:>15.5f} {a_rmse:>15.5f} {imp:>+9.1f}%")
    
    print(f"\n EVALUATIONselesai!")
    print(f"   Output dir: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()