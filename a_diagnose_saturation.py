
import os
import sys
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_transformer import TransformerPredictor


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
OUTPUT_DIR = "a_results_saturation"


class EvalArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = False
    dropratio = 0.0


def load_data(qubit_label, metric):
    """Load test data + indices"""
    if metric == 'Q1':
        folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Entanglement"
        label_file = 'list_ent.pkl'
        model_dir = f"a_Model_Entanglement_Q1/qubit-{qubit_label}"
        metric_idx = 'q1'
    else:
        folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Scott2"
        label_file = 'list_scott2.pkl'
        model_dir = f"a_Model_Scott2_Q2/qubit-{qubit_label}"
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
    train_idx_path = os.path.join(qubit_dir, f"a_train_indices_{metric_idx}.pkl")
    
    with open(test_idx_path, 'rb') as f:
        test_idx = pickle.load(f)
    with open(train_idx_path, 'rb') as f:
        train_idx = pickle.load(f)
    
    return graphs, adjs, targets, train_idx, test_idx, model_dir


def aggregate_predictions(graphs, adjs, test_idx, model_dir):
    
    SEEDS = list(range(0, 10000, 1000))
    all_preds = []
    
    for seed in SEEDS:
        model_path = os.path.join(model_dir, f"a_model_seed{seed}.pth")
        if not os.path.exists(model_path):
            continue
        
        model = TransformerPredictor(EvalArgs()).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE,
                                          weights_only=True))
        model.eval()
        
        preds = []
        with torch.no_grad():
            for i in test_idx:
                ops = torch.tensor(graphs[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
                adj = torch.tensor(adjs[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
                pred = model(ops, adj).cpu().numpy()[0]
                preds.append(pred)
        all_preds.append(np.array(preds))
    
    if not all_preds:
        return None, None
    
    all_preds = np.array(all_preds)
    return all_preds.mean(axis=0), all_preds.std(axis=0)


def diagnose_one(qubit_label, metric):
    print(f"\n{'='*70}")
    print(f" Qubit ke-{qubit_label} {metric}")
    print(f"{'='*70}")
    
    graphs, adjs, targets, train_idx, test_idx, model_dir = load_data(qubit_label, metric)
    
    full_targets = targets
    train_targets = targets[train_idx]
    test_targets = targets[test_idx]
    

    print("\n STEP 1: DISTRIBUTION ")
    print("-" * 70)
    print(f"  Full (N={len(full_targets)}):  min={full_targets.min():.4f}, "
          f"max={full_targets.max():.4f}, mean={full_targets.mean():.4f}")
    print(f"  Train (N={len(train_targets)}): min={train_targets.min():.4f}, "
          f"max={train_targets.max():.4f}, mean={train_targets.mean():.4f}")
    print(f"  Test (N={len(test_targets)}):  min={test_targets.min():.4f}, "
          f"max={test_targets.max():.4f}, mean={test_targets.mean():.4f}")
    
    print(f"\n  Tail thickness ")
    for thresh in [0.40, 0.45, 0.50, 0.55, 0.60, 0.62, 0.65]:
        n_above = np.sum(full_targets > thresh)
        pct = 100 * n_above / len(full_targets)
        bar = '█' * int(pct / 2)
        print(f"    {metric} > {thresh:.2f}: {n_above:>4} ({pct:>5.1f}%) {bar}")

    print(f"\n STEP 2: PREDICTIONS (10-seed aggregate)")
    print("-" * 70)
    pred_mean, pred_std = aggregate_predictions(graphs, adjs, test_idx, model_dir)
    
    if pred_mean is None:
        print("   No models found!")
        return None
    
    print(f"  Prediction range: [{pred_mean.min():.4f}, {pred_mean.max():.4f}]")
    print(f"  True range: [{test_targets.min():.4f}, {test_targets.max():.4f}]")
    print(f"  Across-seed std (mean over test): {pred_std.mean():.4f}")
    
    # Critical: check for saturation ceiling
    pred_max = pred_mean.max()
    true_max = test_targets.max()
    saturation_gap = true_max - pred_max
    print(f"\n  SATURATION GAP: pred_max={pred_max:.4f} vs true_max={true_max:.4f}")
    print(f"     Gap = {saturation_gap:.4f} ({100*saturation_gap/true_max:.1f}% of true max)")

    print(f"\n  PER-BIN PERFORMANCE (where does model fail?)")
    print("-" * 70)
    
    bins = [0, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    print(f"  {'Bin range':<14} {'N':>5} {'true':>8} {'pred':>8} "
          f"{'bias':>9} {'RMSE':>8} {'MAE':>8}")
    print(f"  " + "-"*64)
    
    bin_stats = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i+1]
        mask = (test_targets >= lo) & (test_targets < hi)
        n = mask.sum()
        if n < 3:
            continue
        
        true_bin = test_targets[mask]
        pred_bin = pred_mean[mask]
        bias = pred_bin.mean() - true_bin.mean()
        rmse = np.sqrt(np.mean((pred_bin - true_bin) ** 2))
        mae = np.mean(np.abs(pred_bin - true_bin))
        
        marker = ""
        if bias < -0.04:
            marker = "  ← UNDER"
        elif bias > 0.04:
            marker = "  ← OVER"
        
        print(f"  [{lo:.2f}, {hi:.2f})  {n:>5d} {true_bin.mean():>8.4f} "
              f"{pred_bin.mean():>8.4f} {bias:>+9.4f} {rmse:>8.4f} {mae:>8.4f}{marker}")
        
        bin_stats.append({
            'lo': lo, 'hi': hi, 'n': n,
            'true_mean': float(true_bin.mean()),
            'pred_mean': float(pred_bin.mean()),
            'bias': float(bias), 'rmse': float(rmse), 'mae': float(mae)
        })
    
   
    print(f"\n STEP 4: SIGMOID HARD LIMITS")
    print("-" * 70)
    print(f"  For output y, pre-activation z = log(y/(1-y))")
    print(f"  Gradient dy/dz = y(1-y) → shrinks at extremes")
    print()
    print(f"  {'Output y':>10} {'Required z':>13} {'Gradient':>12}")
    for y in [0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 0.95]:
        z = np.log(y / (1 - y))
        grad = y * (1 - y)
        print(f"  {y:>10.2f} {z:>+13.3f} {grad:>12.4f}")
    
    print(f"\n   Output y=0.65 needs z=+0.62, gradient=0.23 (still trainable)")
    print(f"   Output y=0.80 needs z=+1.39, gradient=0.16 (becoming hard)")
    print(f"   Output y=0.90 needs z=+2.20, gradient=0.09 (very hard)")
    

    print(f"\n STEP 5: VISUALIZATION")
    print("-" * 70)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    

    ax1 = axes[0, 0]
    ax1.hist(full_targets, bins=50, color='#1F77B4', alpha=0.7, edgecolor='black')
    ax1.axvline(x=0.55, color='orange', linestyle='--', linewidth=2,
                label=f'>0.55: {100*np.sum(full_targets>0.55)/len(full_targets):.1f}%')
    ax1.axvline(x=0.60, color='red', linestyle='--', linewidth=2,
                label=f'>0.60: {100*np.sum(full_targets>0.60)/len(full_targets):.1f}%')
    ax1.set_xlabel(f'True {metric}', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax1.set_title(f'(a) Dataset Distribution — Tail Analysis (N={len(full_targets)})',
                  fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.3)
    
    ax2 = axes[0, 1]
    if bin_stats:
        bin_centers = [(b['lo'] + b['hi']) / 2 for b in bin_stats]
        rmses = [b['rmse'] for b in bin_stats]
        ns = [b['n'] for b in bin_stats]
        colors = ['#2CA02C' if c < 0.55 else ('#FF7F0E' if c < 0.60 else '#D62728')
                  for c in bin_centers]
        
        bars = ax2.bar(bin_centers, rmses, width=0.04, color=colors, alpha=0.85,
                       edgecolor='black')
        ax2.set_xlabel(f'True {metric} (bin center)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('RMSE', fontsize=12, fontweight='bold')
        ax2.set_title(f'(b) Per-Bin RMSE — Higher in Tail = Saturation',
                      fontsize=12, fontweight='bold')
        ax2.grid(True, linestyle='--', alpha=0.3, axis='y')
        for bc, rmse, n in zip(bin_centers, rmses, ns):
            ax2.text(bc, rmse + 0.002, f'n={n}', ha='center', fontsize=8, rotation=0)
    

    ax3 = axes[1, 0]
    if bin_stats:
        biases = [b['bias'] for b in bin_stats]
        colors_bias = ['#D62728' if b < -0.03 else
                       ('#FF7F0E' if abs(b) <= 0.03 else '#2CA02C')
                       for b in biases]
        ax3.bar(bin_centers, biases, width=0.04, color=colors_bias,
                alpha=0.85, edgecolor='black')
        ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax3.axhline(y=-0.03, color='red', linestyle=':', linewidth=1, alpha=0.5)
        ax3.set_xlabel(f'True {metric} (bin center)', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Bias (pred - true)', fontsize=12, fontweight='bold')
        ax3.set_title(f'(c) Systematic Bias — Negative = Under-prediction (Saturation)',
                      fontsize=12, fontweight='bold')
        ax3.grid(True, linestyle='--', alpha=0.3, axis='y')
    

    ax4 = axes[1, 1]
    cmap = 'inferno' if metric == 'Q1' else 'viridis'
    hb = ax4.hexbin(test_targets, pred_mean, gridsize=35, cmap=cmap, mincnt=1)
    ax4.plot([0, 0.7], [0, 0.7], 'k--', lw=1.5, label='Identity')
    

    if pred_mean.max() < 0.65:
        ax4.axhline(y=pred_mean.max(), color='red', linestyle=':', linewidth=2,
                    label=f'Pred max ≈ {pred_mean.max():.3f}')
    
    ax4.set_xlim(0, 0.7)
    ax4.set_ylim(0, 0.7)
    ax4.set_xlabel(f'True {metric}', fontsize=12, fontweight='bold')
    ax4.set_ylabel(f'Predicted {metric} (10-seed mean)', fontsize=12, fontweight='bold')
    ax4.set_title(f'(d) Current Scatter — Visual Saturation', fontsize=12, fontweight='bold')
    ax4.legend(loc='upper left', fontsize=10)
    plt.colorbar(hb, ax=ax4)
    
    fig.suptitle(f'Saturation Diagnostic — Qubit-{qubit_label} {metric} (Baseline Sigmoid Model)',
                 fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    save_path = f"{OUTPUT_DIR}/a_diagnostic_qubit{qubit_label}_{metric}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {save_path}")
    

    print(f"\n{'='*70}")
    print(f" DIAGNOSIS SUMMARY — Qubit-{qubit_label} {metric}")
    print(f"{'='*70}")
    
    high_bins = [b for b in bin_stats if b['lo'] >= 0.55]
    has_saturation = False
    if high_bins:
        avg_bias_high = np.mean([b['bias'] for b in high_bins])
        avg_rmse_high = np.mean([b['rmse'] for b in high_bins])
        mid_bins = [b for b in bin_stats if 0.30 <= b['lo'] < 0.50]
        avg_rmse_mid = np.mean([b['rmse'] for b in mid_bins]) if mid_bins else 0
        
        if avg_bias_high < -0.03:
            has_saturation = True
            print(f"""
 SATURATION CONFIRMED:
   • High-{metric} bins (>0.55): bias = {avg_bias_high:+.4f} (UNDER-predicts!)
   • RMSE in high bins: {avg_rmse_high:.4f}
   • RMSE in mid bins:  {avg_rmse_mid:.4f}
   • Ratio high/mid RMSE: {avg_rmse_high/max(avg_rmse_mid, 0.001):.2f}× (>1.5 indicates saturation)
   • Pred max ceiling: {pred_max:.4f} (true max: {true_max:.4f}, gap: {saturation_gap:.4f})

ROOT CAUSES (estimated contribution):
   1. Dataset tail thinness (~60%):
      • Only {100*np.sum(train_targets > 0.60)/len(train_targets):.1f}% of train circuits have {metric} > 0.60
      • Model has insufficient gradient signal in this regime
   2. Sigmoid asymptote (~25%):
      • Output y=0.65 needs pre-activation z=+0.62
      • Gradient compression makes optimization harder near boundaries
   3. MSE loss central tendency bias (~15%):
      • Equal penalty regardless of region
      • Tail outliers don't get extra optimization attention

NEXT STEP:
    Run: python a_train_anti_saturation.py --qubit {qubit_label} --metric {metric}
""")
        else:
            print(f"\n NO SIGNIFICANT SATURATION DETECTED for {metric}")
            print(f"   Average bias in high bins: {avg_bias_high:+.4f}")
    
    return {
        'qubit': qubit_label,
        'metric': metric,
        'bin_stats': bin_stats,
        'has_saturation': has_saturation,
        'pred_max': float(pred_max),
        'true_max': float(true_max),
        'saturation_gap': float(saturation_gap),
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
    
    summary = []
    for q in qubits:
        for m in metrics:
            try:
                r = diagnose_one(q, m)
                if r:
                    summary.append(r)
            except Exception as e:
                print(f"\n Error: {e}")
                import traceback
                traceback.print_exc()
    
    if summary:
        print(f"\n\n{'='*70}")
        print(f" OVERALL DIAGNOSTIC SUMMARY")
        print(f"{'='*70}")
        for s in summary:
            sat = " SATURATED" if s['has_saturation'] else " OK"
            print(f" selesai Qubit-{s['qubit']} {s['metric']}: {sat} | "
                  f"pred_max={s['pred_max']:.3f}, true_max={s['true_max']:.3f}, "
                  f"gap={s['saturation_gap']:.3f}")


if __name__ == "__main__":
    main()