
import os
import sys
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon


OUTPUT_DIR = "a_results_ablation"


def load_ablation_results(metric, n_seeds):
    """Load all 4 qubit configs"""
    qubits = ["4", "5", "6", "Mix"]
    results = {}
    
    for q in qubits:
        path = f"{OUTPUT_DIR}/ablation_qubit{q}_{metric}_n{n_seeds}.pkl"
        if not os.path.exists(path):
            print(f" Not found: {path}")
            continue
        with open(path, 'rb') as f:
            results[q] = pickle.load(f)
    
    return results


def compute_significance_vs_baseline(arch_results, baseline_name="2-2-32"):
    """Compute Wilcoxon p-value vs baseline architecture"""
    if baseline_name not in arch_results:
        return {}
    
    baseline_rmses = np.array(arch_results[baseline_name])
    p_values = {}
    
    for arch_name, rmses in arch_results.items():
        if arch_name == baseline_name:
            p_values[arch_name] = 1.0  # baseline vs itself
            continue
        
        rmses_arr = np.array(rmses)
        try:
            # Wilcoxon signed-rank test (paired by seed)
            if len(rmses_arr) >= 6 and len(baseline_rmses) >= 6:
                stat, p = wilcoxon(rmses_arr, baseline_rmses, alternative='greater')
                # 'greater' = H1: arch RMSE > baseline RMSE
                p_values[arch_name] = float(p)
            else:
                p_values[arch_name] = None
        except Exception:
            p_values[arch_name] = None
    
    return p_values


def plot_ablation_4panel(results, metric):
    """Create 4-panel boxplot for ablation (Q1 paper aesthetic)"""
    sns.set_theme(style="whitegrid")
    
    qubits = ["4", "5", "6", "Mix"]
    titles = {
        "4": "(a) 4-qubit circuits",
        "5": "(b) 5-qubit circuits",
        "6": "(c) 6-qubit circuits",
        "Mix": "(d) Combined dataset (Mix)",
    }
    
    base_color = "#D1D5DB"
    highlight_color = "#1E40AF"
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    summary_table = []
    
    for i, q in enumerate(qubits):
        ax = axes[i]
        
        if q not in results:
            ax.text(0.5, 0.5, f"No data for qubit-{q}",
                    transform=ax.transAxes, ha='center', va='center', fontsize=12)
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        
        config_data = results[q]
        arch_results = config_data['results']
        
        # Compute significance
        p_values = compute_significance_vs_baseline(arch_results)
        
        # Prepare data for plotting
        labels = []
        data = []
        for arch_name, rmses in arch_results.items():
            labels.append(arch_name)
            data.append(rmses)
        
        # highlight baseline 2-2-32
        colors = [highlight_color if l == "2-2-32" else base_color for l in labels]
        
        # Boxplot
        bp = sns.boxplot(
            data=data, ax=ax, palette=colors,
            showfliers=False, width=0.6, linewidth=1.2,
            boxprops=dict(alpha=0.75)
        )
        
        # Stripplot overlay (raw data points)
        sns.stripplot(
            data=data, ax=ax,
            size=3.5, color=".25", alpha=0.55, jitter=0.15
        )
        
        # Significance markers
        baseline_idx = labels.index("2-2-32") if "2-2-32" in labels else None
        if baseline_idx is not None:
            y_max = max([max(d) for d in data]) * 1.05
            for idx, label in enumerate(labels):
                if idx == baseline_idx:
                    continue
                p = p_values.get(label)
                if p is not None and p < 0.05:
                    sig_marker = "***" if p < 0.001 else ("**" if p < 0.01 else "*")
                    ax.text(idx, y_max, sig_marker, ha='center', fontsize=11,
                            color='red', fontweight='bold')
        
        ax.set_title(titles[q], fontsize=13, fontweight='bold', pad=12)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
        ax.set_ylabel("RMSE (final epoch)", fontsize=11, fontweight='bold')
        ax.set_xlabel("")
        sns.despine(ax=ax)
        ax.grid(True, axis='y', linestyle='--', alpha=0.3)
        
        for arch_name, rmses in arch_results.items():
            rmses_arr = np.array(rmses)
            p_val = p_values.get(arch_name, None)
            summary_table.append({
                'qubit': q,
                'arch': arch_name,
                'mean': float(rmses_arr.mean()),
                'std': float(rmses_arr.std()),
                'min': float(rmses_arr.min()),
                'max': float(rmses_arr.max()),
                'p_vs_baseline': p_val,
            })
    
    first_q = list(results.keys())[0] if results else None
    n_seeds = results[first_q]['n_seeds'] if first_q else "?"
    
    metric_label = "Meyer–Wallach $Q_1$" if metric == "Q1" else "Scott Order-2 $Q_2$"
    fig.suptitle(
        f'Architecture Ablation Study — {metric_label}\n'
        f'(Audit-aligned: {n_seeds} seeds, 100 epochs, final-epoch RMSE; '
        f'highlighted: baseline 2-2-32)',
        fontsize=14, fontweight='bold', y=0.995
    )
    
    fig.text(0.5, 0.005,
             "Significance vs baseline (Wilcoxon test, H1: arch RMSE > baseline RMSE):  "
             "* p < 0.05    ** p < 0.01    *** p < 0.001",
             ha='center', fontsize=10, style='italic')
    
    plt.tight_layout()
    
    save_path = f"{OUTPUT_DIR}/a_PAPER_FIGURE_ablation_{metric}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n Saved: {save_path}")
    
    return summary_table


def print_summary_table(summary, metric):
    """Print Appendix E table for paper"""
    print(f"\n{'='*80}")
    print(f"📋 APPENDIX E TABLE — {metric} Ablation Summary")
    print(f"{'='*80}\n")
    
    # Header
    print(f"  {'Qubit':<6} {'Architecture':<14} {'RMSE (mean ± std)':<22} "
          f"{'Min–Max':<18} {'p-value':<10}")
    print(f"  " + "-"*72)
    
    qubits = ["4", "5", "6", "Mix"]
    for q in qubits:
        rows = [r for r in summary if r['qubit'] == q]
        if not rows:
            continue
        # Sort: baseline first, then by mean RMSE
        rows.sort(key=lambda r: (r['arch'] != '2-2-32', r['mean']))
        
        for r in rows:
            arch = r['arch']
            mean_std = f"{r['mean']:.5f} ± {r['std']:.5f}"
            min_max = f"{r['min']:.4f}–{r['max']:.4f}"
            p = r['p_vs_baseline']
            
            if arch == '2-2-32':
                p_str = "(baseline)"
                marker = " ⭐"
            elif p is None:
                p_str = "n/a"
                marker = ""
            elif p < 0.001:
                p_str = "<0.001 ***"
                marker = ""
            elif p < 0.01:
                p_str = f"{p:.4f} **"
                marker = ""
            elif p < 0.05:
                p_str = f"{p:.4f} *"
                marker = ""
            else:
                p_str = f"{p:.4f}"
                marker = ""
            
            print(f"  {q:<6} {arch:<14} {mean_std:<22} {min_max:<18} {p_str}{marker}")
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", type=str, required=True,
                        choices=["Q1", "Q2", "both"])
    parser.add_argument("--n_seeds", type=int, default=10)
    args = parser.parse_args()
    
    metrics = ["Q1", "Q2"] if args.metric == "both" else [args.metric]
    
    for m in metrics:
        print(f"\n{'#'*70}")
        print(f"# Plotting ablation for {m}")
        print(f"{'#'*70}")
        
        results = load_ablation_results(m, args.n_seeds)
        if not results:
            print(f" No ablation results for {m} (n_seeds={args.n_seeds})")
            print(f"   Run a_paper_ablation_audit_aligned.py first!")
            continue
        
        summary = plot_ablation_4panel(results, m)
        print_summary_table(summary, m)
    
    print(f"\n FINISHED")
    print(f"   Output: {OUTPUT_DIR}/a_PAPER_FIGURE_ablation_*.png")


if __name__ == '__main__':
    main()