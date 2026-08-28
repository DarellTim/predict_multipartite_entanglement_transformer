
import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde, ks_2samp, wasserstein_distance
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# KONFIGURASI

QUBIT = 6
NUM_RESAMPLES = 100  
SAMPLE_SIZES = [500, 1000, 3000, 5000]
GRID_POINTS = 200  

METRICS = {
    'MW': {
        'path': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Entanglement/list_ent.pkl',
        'label': 'Meyer-Wallach',
        'short': 'mw'
    },
    'Scott2': {
        'path': f'GeneratedCircuits/qubit-{QUBIT}/Graph_Scott2/list_scott2.pkl',
        'label': 'Scott Order-2',
        'short': 'scott2'
    }
}

COLORS = {500: '#D62728', 1000: '#1F77B4', 3000: '#2CA02C', 5000: '#D4AF37'}

# UTILITIES

def load_metric_values(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return np.array([item[2] for item in data])

def compute_resampled_kdes(values, sample_size, num_resamples, x_grid):
    kde_matrix = np.zeros((num_resamples, len(x_grid)))
    ks_stats = []
    wasserstein_dists = []
    for i in range(num_resamples):
        rng = np.random.default_rng(seed=i)
        subset = rng.choice(values, size=sample_size, replace=False)
        kde = gaussian_kde(subset)
        kde_matrix[i] = kde(x_grid)
        ks_stat, _ = ks_2samp(subset, values)
        w_dist = wasserstein_distance(subset, values)
        ks_stats.append(ks_stat)
        wasserstein_dists.append(w_dist)
    return kde_matrix, np.array(ks_stats), np.array(wasserstein_dists)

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

# PLOTTING FUNCTION

def plot_combined_convergence(metrics_dict, output_dir):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5), sharex='row')
    stats_records = []

    for row_idx, (metric_name, metric_info) in enumerate(metrics_dict.items()):
        if not os.path.exists(metric_info['path']): continue
            
        values = load_metric_values(metric_info['path'])
        x_min, x_max = max(0.0, values.min() - 0.02), min(1.0, values.max() + 0.02)
        x_grid = np.linspace(x_min, x_max, GRID_POINTS)
        pop_density = gaussian_kde(values)(x_grid)
        
        for col_idx, N in enumerate(SAMPLE_SIZES):
            ax = axes[row_idx, col_idx]
            kde_matrix, ks_stats, w_dists = compute_resampled_kdes(values, N, NUM_RESAMPLES, x_grid)
            
            mean_kde, std_kde = kde_matrix.mean(axis=0), kde_matrix.std(axis=0)
            color = COLORS[N]
            
            # Plot
            ax.plot(x_grid, mean_kde, color=color, linewidth=1.8)
            ax.fill_between(x_grid, mean_kde - std_kde, mean_kde + std_kde, color=color, alpha=0.3, linewidth=0)
            ax.plot(x_grid, pop_density, color='black', linewidth=1.8, linestyle='--')
            
            
            panel_letter = chr(97 + row_idx * 4 + col_idx)
            ax.text(-0.05, 1.08, f'({panel_letter})', transform=ax.transAxes, 
                    fontsize=14, fontweight='bold', va='bottom', ha='right')
            
            ax.set_ylim(bottom=0)
            if row_idx == 1: ax.set_xlabel('Entanglement Value', fontsize=12, fontweight='bold')
            if col_idx == 0: ax.set_ylabel(f'Density\n({metric_info["label"]})', fontsize=12, fontweight='bold')
            if row_idx == 0: ax.set_title(f'$N = {N}$', fontsize=14, fontweight='bold', pad=12)
            
            
            stats_text = (f"$W_2 = {w_dists.mean():.4f} \\pm {w_dists.std():.4f}$\n"
                          f"$KS = {ks_stats.mean():.4f} \\pm {ks_stats.std():.4f}$")
            ax.text(0.04, 0.96, stats_text, transform=ax.transAxes, fontsize=9, 
                    va='top', ha='left', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray', alpha=0.8))
            
            stats_records.append({'metric': metric_name, 'N': N, 'W2': w_dists.mean(), 'KS': ks_stats.mean()})


    fig.suptitle(f'Distribution Stability under Resampling ($R={NUM_RESAMPLES}$ resamples)\n'
                 f'Top: Meyer-Wallach | Bottom: Scott Order-2 (Qubit-{QUBIT})',
                 fontsize=16, fontweight='bold', y=0.98)

    legend_elements = [
        Line2D([0], [0], color='black', linestyle='--', linewidth=1.8, label='Population ($N=10000$)'),
        Patch(facecolor='gray', alpha=0.3, label='Resampling $\pm 1\sigma$'),
    ]
    for N, color in COLORS.items():
       
        legend_elements.append(Line2D([0], [0], color=color, linewidth=1.8, label=f'Sample mean ($N={N}$)'))

  
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.935),
               ncol=6, frameon=False, fontsize=10.5, columnspacing=1.0)

    # Layout adjustment
    plt.tight_layout()
    plt.subplots_adjust(top=0.82, hspace=0.35) 

    output_file = os.path.join(output_dir, 'A1_distribution_convergence_final.png')
    plt.savefig(output_file, dpi=600, bbox_inches='tight')
    plt.close()
    return stats_records


# EXECUTION

def main():
    output_dir = "figures_appendix"
    os.makedirs(output_dir, exist_ok=True)
    setup_paper_style()
    plot_combined_convergence(METRICS, output_dir)
    print(f"selesai: {output_dir}/A1_distribution_convergence_final.png")

if __name__ == '__main__':
    main()