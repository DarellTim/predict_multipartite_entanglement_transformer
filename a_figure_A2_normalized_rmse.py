
import os
import csv
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# KONFIGURASI

QUBIT = 6
INPUT_CSV = "figures_appendix/A2_rmse_results.csv"
OUTPUT_DIR = "figures_appendix"

METRICS_INFO = {
    'MW': {
        'path': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Entanglement/list_ent.pkl',
        'display': 'Meyer-Wallach',
        'color': '#D62728',
        'marker': 'o'
    },
    'Scott2': {
        'path': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Scott2/list_scott2.pkl',
        'display': 'Scott Order-2',
        'color': '#1F77B4',
        'marker': 's'
    },
    'Scott3': {
        'path': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Scott3/list_scott3.pkl',
        'display': 'Scott Order-3',
        'color': '#2CA02C',
        'marker': '^'
    },
    'Scott4': {
        'path': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Scott4/list_scott4.pkl',
        'display': 'Scott Order-4',
        'color': '#D4AF37',
        'marker': 'D'
    }
}

SEEDS = [0, 1000, 2000]

# LOAD DATA

def load_rmse_results(csv_path):
    """Load CSV hasil A2"""
    results = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            metric = row['metric']
            N = int(row['N'])
            rmse = float(row['rmse'])
            if metric not in results:
                results[metric] = {}
            if N not in results[metric]:
                results[metric][N] = []
            results[metric][N].append(rmse)
    return results


def get_value_ranges(metrics_info):
    """Hitung range [min, max] nilai entanglement per metric dari data asli"""
    ranges = {}
    for metric_name, info in metrics_info.items():
        if not os.path.exists(info['path']):
            print(f" Tidak ada data untuk {metric_name}, skip range calculation")
            ranges[metric_name] = (0.0, 1.0)
            continue
        with open(info['path'], 'rb') as f:
            data = pickle.load(f)
        values = np.array([item[2] for item in data])
        ranges[metric_name] = (values.min(), values.max())
        print(f"   {metric_name}: range [{values.min():.4f}, {values.max():.4f}]")
    return ranges

# PLOTTING

def setup_paper_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.2,
        'ytick.major.width': 1.2,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
    })
    sns.set_theme(style="ticks", context="paper", font_scale=1.3)


def plot_comparison(results, ranges, output_dir):
    """Side-by-side: absolute RMSE (kiri) vs normalized RMSE (kanan)"""
    setup_paper_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for metric_name, info in METRICS_INFO.items():
        if metric_name not in results:
            continue
        
        ns = sorted(results[metric_name].keys())
        rmses = [results[metric_name][n] for n in ns]
        means = [np.mean(r) for r in rmses]
        stds = [np.std(r) for r in rmses]
        
        val_min, val_max = ranges[metric_name]
        val_range = val_max - val_min
        norm_means = [m / val_range for m in means]
        norm_stds = [s / val_range for s in stds]
        
        # Plot kiri: absolute RMSE
        axes[0].errorbar(ns, means, yerr=stds,
                         marker=info['marker'], markersize=8,
                         color=info['color'], linewidth=2,
                         capsize=4, capthick=1.5,
                         label=info['display'])
        
        # Plot kanan: normalized RMSE
        axes[1].errorbar(ns, norm_means, yerr=norm_stds,
                         marker=info['marker'], markersize=8,
                         color=info['color'], linewidth=2,
                         capsize=4, capthick=1.5,
                         label=info['display'])
    

    axes[0].set_xlabel('Sampling size $N$', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('RMSE on test set', fontsize=13, fontweight='bold')
    axes[0].set_xscale('log')
    axes[0].legend(frameon=False, fontsize=11, loc='upper right')
    axes[0].grid(True, linestyle='--', alpha=0.4)
    axes[0].set_title('Absolute RMSE', fontsize=13, fontweight='bold', pad=10)
    axes[0].text(-0.08, 1.05, '(a)', transform=axes[0].transAxes,
                 fontsize=14, fontweight='bold')
    
   
    axes[1].set_xlabel('Sampling size $N$', fontsize=13, fontweight='bold')
    axes[1].set_ylabel('Normalized RMSE (RMSE / range)', fontsize=13, fontweight='bold')
    axes[1].set_xscale('log')
    axes[1].legend(frameon=False, fontsize=11, loc='upper right')
    axes[1].grid(True, linestyle='--', alpha=0.4)
    axes[1].set_title('Normalized RMSE', fontsize=13, fontweight='bold', pad=10)
    axes[1].text(-0.08, 1.05, '(b)', transform=axes[1].transAxes,
                 fontsize=14, fontweight='bold')
    
    fig.suptitle(f'RMSE Convergence with Sampling Size (Qubit-{QUBIT})\n'
                 f'Normalized by value range per metric',
                 fontsize=13, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'A2_rmse_comparison_normalized.png')
    plt.savefig(output_file, dpi=600, bbox_inches='tight')
    plt.close()
    print(f" Saved: {output_file}")


def save_normalized_table(results, ranges, output_dir):
    """Save tabel normalized RMSE untuk paper"""
    csv_path = os.path.join(output_dir, 'A2_normalized_rmse_table.csv')
    
    rows = []
    for metric_name, info in METRICS_INFO.items():
        if metric_name not in results:
            continue
        val_min, val_max = ranges[metric_name]
        val_range = val_max - val_min
        
        for N in sorted(results[metric_name].keys()):
            rmses = results[metric_name][N]
            abs_mean = np.mean(rmses)
            abs_std = np.std(rmses)
            norm_mean = abs_mean / val_range
            norm_std = abs_std / val_range
            rows.append({
                'metric': metric_name,
                'display': info['display'],
                'N': N,
                'val_range': f"{val_range:.4f}",
                'abs_rmse_mean': f"{abs_mean:.5f}",
                'abs_rmse_std': f"{abs_std:.5f}",
                'norm_rmse_mean': f"{norm_mean:.5f}",
                'norm_rmse_std': f"{norm_std:.5f}"
            })
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    
    print(f" Table saved: {csv_path}")
    
    print(f"\n{'='*80}")
    print(f"SUMMARY TABLE: Final Performance at N=8000")
    print(f"{'='*80}")
    print(f"{'Metric':<14} {'Range':<8} {'Abs RMSE':<12} {'Norm RMSE':<12} {'Interpretation'}")
    print(f"{'-'*80}")
    
    for row in rows:
        if int(row['N']) == 8000:
            norm = float(row['norm_rmse_mean'])
            if norm < 0.082:
                interp = " Best relative"
            elif norm > 0.086:
                interp = " Hardest relative"
            else:
                interp = "— Middle"
            print(f"{row['display']:<14} {row['val_range']:<8} "
                  f"{row['abs_rmse_mean']:<12} {row['norm_rmse_mean']:<12} {interp}")
    print(f"{'='*80}")
    print("\n Note: Normalized RMSE lebih fair untuk perbandingan antar-metric")
    print("   karena mengoreksi perbedaan range nilai antar Scott Order.")

# MAIN

def main():
    print(" Figure A2 Normalized RMSE")
    print(f"   Input: {INPUT_CSV}")
    print()
    
    if not os.path.exists(INPUT_CSV):
        print(f" File tidak ditemukan: {INPUT_CSV}")
        print("   Jalankan a_figure_A2_rmse_vs_sampling.py dulu!")
        return
    
    # Load results
    print(" Loading RMSE results...")
    results = load_rmse_results(INPUT_CSV)
    print(f"   Metrics found: {list(results.keys())}")
    
    # Get value ranges dari data asli
    print("\n Computing value ranges...")
    ranges = get_value_ranges(METRICS_INFO)
    
    # Plot & save
    print("\n Generating plots...")
    plot_comparison(results, ranges, OUTPUT_DIR)
    save_normalized_table(results, ranges, OUTPUT_DIR)
    
    print(f"\nselesai {OUTPUT_DIR}/")


if __name__ == '__main__':
    main()