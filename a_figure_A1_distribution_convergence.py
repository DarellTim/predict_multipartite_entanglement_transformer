
import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde, ks_2samp, wasserstein_distance
from tqdm import tqdm

# KONFIGURASI

QUBIT = 6
NUM_RESAMPLES = 100  
SAMPLE_SIZES = [500, 1000, 3000, 5000]
GRID_POINTS = 200  

METRICS = {
    'MW': {
        'path': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Entanglement/list_ent.pkl',
        'label': 'Entanglement (Meyer-Wallach)',
        'short': 'mw'
    },
    'Scott2': {
        'path': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Scott2/list_scott2.pkl',
        'label': 'Entanglement (Scott Order-2)',
        'short': 'scott2'
    },
    'Scott3': {
        'path': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Scott3/list_scott3.pkl',
        'label': 'Entanglement (Scott Order-3)',
        'short': 'scott3'
    },
    'Scott4': {
        'path': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Scott4/list_scott4.pkl',
        'label': 'Entanglement (Scott Order-4)',
        'short': 'scott4'
    }
}

COLORS = {500: '#D62728', 1000: '#1F77B4', 3000: '#2CA02C', 5000: '#D4AF37'}

# DATA LOADING

def load_metric_values(path):
    """Load entanglement values dari list pkl, ekstrak kolom [2]"""
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return np.array([item[2] for item in data])

# DISTRIBUTION CONVERGENCE ANALYSIS

def compute_resampled_kdes(values, sample_size, num_resamples, x_grid):

    kde_matrix = np.zeros((num_resamples, len(x_grid)))
    ks_stats = []
    wasserstein_dists = []
    
    for i in range(num_resamples):
        rng = np.random.default_rng(seed=i) 
        subset = rng.choice(values, size=sample_size, replace=False)
        
        # KDE
        kde = gaussian_kde(subset)
        kde_matrix[i] = kde(x_grid)
        
        # Quantitative metrics
        ks_stat, _ = ks_2samp(subset, values)
        w_dist = wasserstein_distance(subset, values)
        ks_stats.append(ks_stat)
        wasserstein_dists.append(w_dist)
    
    return kde_matrix, np.array(ks_stats), np.array(wasserstein_dists)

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


def plot_metric_convergence(metric_name, metric_info, output_dir):
    """Plot Figure A1-style untuk satu metric"""
    print(f"\n{'='*60}")
    print(f" Processing metric: {metric_name}")
    print(f"{'='*60}")
    
    # Load population
    if not os.path.exists(metric_info['path']):
        print(f" Tidak ada data: {metric_info['path']}")
        return None
    
    values = load_metric_values(metric_info['path'])
    print(f" Loaded {len(values)} values, range [{values.min():.4f}, {values.max():.4f}]")
    
    x_min = max(0.0, values.min() - 0.02)
    x_max = min(1.0, values.max() + 0.02)
    x_grid = np.linspace(x_min, x_max, GRID_POINTS)
    
    pop_kde = gaussian_kde(values)
    pop_density = pop_kde(x_grid)
    
    stats_records = []
    
    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
    axes = axes.flatten()
    
    for idx, N in enumerate(SAMPLE_SIZES):
        ax = axes[idx]
        
        print(f"  ⚙️ N={N}: running {NUM_RESAMPLES} resamples...")
        kde_matrix, ks_stats, w_dists = compute_resampled_kdes(
            values, N, NUM_RESAMPLES, x_grid
        )
        
        mean_kde = kde_matrix.mean(axis=0)
        std_kde = kde_matrix.std(axis=0)
        
        color = COLORS[N]
        
        # Plot mean line
        ax.plot(x_grid, mean_kde, color=color, linewidth=1.8,
                label=f'Sample mean ($N={N}$, $R={NUM_RESAMPLES}$)')
        
        # Plot stability band
        ax.fill_between(x_grid, mean_kde - std_kde, mean_kde + std_kde,
                        color=color, alpha=0.3, linewidth=0,
                        label='Resampling $\\pm 1\\sigma$')
        
        # Plot population reference
        ax.plot(x_grid, pop_density, color='black', linewidth=1.8,
                linestyle='--', label=f'Population ($N={len(values)}$)')
        
        # Panel label
        ax.text(-0.05, 1.05, f'({chr(97+idx)})',
                transform=ax.transAxes, fontsize=14, fontweight='bold',
                va='bottom', ha='right')
        
        ax.legend(frameon=False, loc='upper left', fontsize=9)
        ax.set_ylim(bottom=0)
        
        # Labels
        if idx >= 2:
            ax.set_xlabel(metric_info['label'], fontsize=12, fontweight='bold')
        if idx % 2 == 0:
            ax.set_ylabel('Probability Density', fontsize=12, fontweight='bold')
        
        # Inset stats text
        stats_text = (f"$W_2 = {w_dists.mean():.4f} \\pm {w_dists.std():.4f}$\n"
                      f"$KS = {ks_stats.mean():.4f} \\pm {ks_stats.std():.4f}$")
        ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
                fontsize=8, va='top', ha='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          edgecolor='gray', alpha=0.8))
        
        stats_records.append({
            'metric': metric_name,
            'N': N,
            'wasserstein_mean': w_dists.mean(),
            'wasserstein_std': w_dists.std(),
            'ks_mean': ks_stats.mean(),
            'ks_std': ks_stats.std(),
        })
    
    fig.suptitle(f'Distribution Stability under Resampling: {metric_info["label"]}\n'
                 f'(Qubit-{QUBIT}, $R={NUM_RESAMPLES}$ resamples per panel)',
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    output_file = os.path.join(output_dir,
                               f'A1_distribution_convergence_{metric_info["short"]}.png')
    plt.savefig(output_file, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {output_file}")
    
    return stats_records

# MAIN

def main():
    print(" Figure A1: Distribution Convergence with Multiple Resampling")
    print(f"   Qubit: {QUBIT}")
    print(f"   Sample sizes: {SAMPLE_SIZES}")
    print(f"   Resamples per size: {NUM_RESAMPLES}")
    
    output_dir = "figures_appendix"
    os.makedirs(output_dir, exist_ok=True)
    
    setup_paper_style()
    
    all_stats = []
    for metric_name, metric_info in METRICS.items():
        records = plot_metric_convergence(metric_name, metric_info, output_dir)
        if records:
            all_stats.extend(records)
    
    if all_stats:
        import csv
        csv_path = os.path.join(output_dir, 'A1_convergence_metrics.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_stats[0].keys())
            writer.writeheader()
            writer.writerows(all_stats)
        print(f"\n Quantitative metrics saved: {csv_path}")
        
        print(f"\n{'='*80}")
        print(f"{'Metric':<10} {'N':<8} {'W2_mean':<12} {'W2_std':<12} {'KS_mean':<12} {'KS_std':<12}")
        print(f"{'='*80}")
        for r in all_stats:
            print(f"{r['metric']:<10} {r['N']:<8} "
                  f"{r['wasserstein_mean']:<12.5f} {r['wasserstein_std']:<12.5f} "
                  f"{r['ks_mean']:<12.5f} {r['ks_std']:<12.5f}")
        print(f"{'='*80}")
        print("\n Interpretasi: Wasserstein W2 dan KS statistic menurun seiring N naik,")
        print("   menunjukkan konvergensi distribusi sampel ke populasi.")
    
    print(f"\n Selesai {output_dir}/")


if __name__ == '__main__':
    main()