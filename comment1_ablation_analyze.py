

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

BASE_DIR = "a_results_ablation_dag"
VARIANTS = ['directed', 'undirected', 'none']
METRICS = ['Q1', 'Q2']
QUBITS = ['4', '5', '6', 'Mix']


def load_log(metric, qubit):
    """Load training log for one config"""
    path = os.path.join(BASE_DIR, metric, f"qubit-{qubit}", "training_log.csv")
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            row['rmse'] = float(row['rmse'])
            row['rho'] = float(row['rho'])
            row['tau'] = float(row['tau'])
            row['r2'] = float(row['r2'])
            row['seed'] = int(row['seed'])
            rows.append(row)
    return rows


def aggregate():
    """Build full summary"""
    summary = []
    for metric in METRICS:
        for qubit in QUBITS:
            rows = load_log(metric, qubit)
            if rows is None:
                print(f"  Missing: {metric}/{qubit}")
                continue
            for variant in VARIANTS:
                var_rows = [r for r in rows if r['variant'] == variant]
                if not var_rows:
                    continue
                rmses = [r['rmse'] for r in var_rows]
                rhos = [r['rho'] for r in var_rows]
                taus = [r['tau'] for r in var_rows]
                r2s = [r['r2'] for r in var_rows]
                
                summary.append({
                    'metric': metric,
                    'qubit': qubit,
                    'variant': variant,
                    'n_seeds': len(var_rows),
                    'rmse_mean': np.mean(rmses),
                    'rmse_std': np.std(rmses, ddof=1) if len(rmses) > 1 else 0.0,
                    'rho_mean': np.mean(rhos),
                    'rho_std': np.std(rhos, ddof=1) if len(rhos) > 1 else 0.0,
                    'tau_mean': np.mean(taus),
                    'tau_std': np.std(taus, ddof=1) if len(taus) > 1 else 0.0,
                    'r2_mean': np.mean(r2s),
                    'r2_std': np.std(r2s, ddof=1) if len(r2s) > 1 else 0.0,
                    'rmses_raw': rmses,
                })
    return summary


def compute_deltas(summary):
    """Compute delta-RMSE vs directed baseline + t-test"""
    deltas = []
    for metric in METRICS:
        for qubit in QUBITS:
            entries = [s for s in summary if s['metric'] == metric and s['qubit'] == qubit]
            if not entries:
                continue
            directed = next((e for e in entries if e['variant'] == 'directed'), None)
            if directed is None:
                continue
            
            for e in entries:
                delta = e['rmse_mean'] - directed['rmse_mean']
                # Two-sample t-test if we have multiple seeds
                if len(e['rmses_raw']) > 1 and len(directed['rmses_raw']) > 1 \
                   and e['variant'] != 'directed':
                    t_stat, p_val = stats.ttest_ind(
                        e['rmses_raw'], directed['rmses_raw'], equal_var=False
                    )
                else:
                    t_stat, p_val = None, None
                
                deltas.append({
                    'metric': metric,
                    'qubit': qubit,
                    'variant': e['variant'],
                    'rmse_mean': e['rmse_mean'],
                    'rmse_std': e['rmse_std'],
                    'delta': delta,
                    'delta_relative_pct': 100 * delta / directed['rmse_mean'] if directed['rmse_mean'] > 0 else 0,
                    't_stat': t_stat,
                    'p_value': p_val,
                })
    return deltas


def print_table(deltas):
    """Print human-readable table"""
    print("\n" + "="*100)
    print("  ABLATION RESULTS — Effect of DAG Encoding Variant on RMSE")
    print("="*100)
    print(f"{'Metric':<8} {'Qubit':<7} {'Variant':<12} {'RMSE mean±std':<20} {'Δ vs directed':<18} {'Δ%':<8} {'p-value':<10}")
    print("-" * 100)
    
    last_key = None
    for d in deltas:
        key = (d['metric'], d['qubit'])
        if key != last_key and last_key is not None:
            print()
        last_key = key
        
        rmse_str = f"{d['rmse_mean']:.5f} ± {d['rmse_std']:.5f}"
        if d['variant'] == 'directed':
            delta_str = "(baseline)"
            pct_str = "—"
            pval_str = "—"
        else:
            sign = "+" if d['delta'] > 0 else ""
            delta_str = f"{sign}{d['delta']*1000:.2f} × 10⁻³"
            pct_str = f"{sign}{d['delta_relative_pct']:.1f}%"
            pval_str = f"{d['p_value']:.4f}" if d['p_value'] is not None else "N/A"
        
        print(f"{d['metric']:<8} {d['qubit']:<7} {d['variant']:<12} {rmse_str:<20} {delta_str:<18} {pct_str:<8} {pval_str:<10}")


def save_csv(deltas, path):
    """Save full summary CSV"""
    fields = ['metric', 'qubit', 'variant', 'rmse_mean', 'rmse_std',
              'delta', 'delta_relative_pct', 't_stat', 'p_value']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for d in deltas:
            w.writerow({k: d.get(k, '') for k in fields})
    print(f"\nFull summary saved: {path}")


def make_figure(summary, save_path):
    """Bar chart: RMSE per variant, grouped by (metric, qubit)"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    
    colors = {'directed': '#185FA5', 'undirected': '#E8A338', 'none': '#C44A4A'}
    
    for ax_idx, metric in enumerate(METRICS):
        ax = axes[ax_idx]
        x_positions = np.arange(len(QUBITS))
        width = 0.27
        
        for i, variant in enumerate(VARIANTS):
            means = []
            stds = []
            for qubit in QUBITS:
                e = next((s for s in summary 
                         if s['metric'] == metric and s['qubit'] == qubit 
                         and s['variant'] == variant), None)
                if e:
                    means.append(e['rmse_mean'])
                    stds.append(e['rmse_std'])
                else:
                    means.append(np.nan)
                    stds.append(0)
            
            offset = (i - 1) * width
            ax.bar(x_positions + offset, means, width,
                   yerr=stds, capsize=4,
                   label=variant, color=colors[variant], edgecolor='black', linewidth=0.5)
        
        ax.set_xticks(x_positions)
        ax.set_xticklabels(QUBITS)
        ax.set_xlabel('Dataset')
        ax.set_ylabel('RMSE (final epoch)')
        ax.set_title(f'{metric}: Ablation on DAG Encoding Variant')
        ax.legend(loc='best', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Figure saved: {save_path}")


def main():
    print("Loading ablation results...")
    summary = aggregate()
    
    if not summary:
        print("No results found. Run comment1_ablation_train.py first.")
        return
    
    deltas = compute_deltas(summary)
    print_table(deltas)
    
    csv_path = os.path.join(BASE_DIR, "ablation_summary.csv")
    save_csv(deltas, csv_path)
    
    fig_path = os.path.join(BASE_DIR, "ablation_comparison.png")
    make_figure(summary, fig_path)
    
    # ===== Print paper-ready interpretation =====
    print("\n" + "="*100)
    print("  PAPER-READY INTERPRETATION")
    print("="*100)
    
    # Aggregate delta for each (variant) over all (metric, qubit) combos
    for variant in ['undirected', 'none']:
        var_deltas = [d for d in deltas if d['variant'] == variant]
        if not var_deltas:
            continue
        mean_delta = np.mean([d['delta'] for d in var_deltas])
        mean_pct = np.mean([d['delta_relative_pct'] for d in var_deltas])
        sig_count = sum(1 for d in var_deltas if d['p_value'] is not None and d['p_value'] < 0.05)
        total = sum(1 for d in var_deltas if d['p_value'] is not None)
        
        print(f"\n  {variant.upper()} encoding (vs directed):")
        print(f"    Average ΔRMSE: +{mean_delta*1000:.2f} × 10⁻³ ({mean_pct:+.1f}%)")
        print(f"    Statistically significant (p<0.05) in {sig_count}/{total} configs")


if __name__ == '__main__':
    main()