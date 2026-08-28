
import os
import sys
import pickle
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import konfigurasi path dari file FUSION
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a_qig_train_v2 import METRIC_CFG

SEEDS = list(range(0, 10000, 1000))
QUBITS = ["4", "5", "6", "Mix"]
OUTPUT_DIR = "a_results_figs"

# Skema warna sesuai desain
COLORS = {
    'q1_train': '#1F449C', # Biru tua
    'q1_test':  '#D01C1F', # Merah tua
    'q2_train': '#2CA02C', # Hijau
    'q2_test':  '#FF7F0E'  # Oranye
}

def get_stats(metric, qubit_label):
    """
    Load FUSION histories untuk metrik tertentu dan return mean/std 
    untuk train & test set, menyesuaikan agar tahan terhadap run yang terputus.
    """
    root = f"{METRIC_CFG[metric]['root']}_qig_fusion"
    te_all = []
    tr_all = []
    
    for seed in SEEDS:
        path = f"{root}/qubit-{qubit_label}/a_history_seed{seed}.pkl"
        if os.path.exists(path):
            with open(path, 'rb') as f:
                h = pickle.load(f)
                if h.get("test_loss"): 
                    te_all.append(h["test_loss"])
                if h.get("train_loss") and any(h["train_loss"]): 
                    tr_all.append(h["train_loss"])
                
    if not te_all:
        return None
        
    # Sinkronisasi panjang epoch (jika ada run yang terhenti lebih awal)
    L_te = min(len(x) for x in te_all)
    test_matrix = np.array([x[:L_te] for x in te_all])
    
    stats = {
        'n_epochs_test': L_te,
        'test_mean': test_matrix.mean(axis=0),
        'test_std': test_matrix.std(axis=0),
        'max_y': test_matrix[:, 1:].max() if L_te > 1 else test_matrix.max()
    }
    
    # Handle train loss (beberapa konfigurasi qubit mungkin hanya merekam test_loss)
    if tr_all:
        L_tr = min(len(x) for x in tr_all)
        train_matrix = np.array([x[:L_tr] for x in tr_all])
        stats['n_epochs_train'] = L_tr
        stats['train_mean'] = train_matrix.mean(axis=0)
        stats['train_std'] = train_matrix.std(axis=0)
        
        # Update max_y dengan mempertimbangkan train loss (mengabaikan epoch 0)
        max_tr = train_matrix[:, 1:].max() if L_tr > 1 else train_matrix.max()
        stats['max_y'] = max(stats['max_y'], max_tr)
    else:
        stats['train_mean'] = None
        
    return stats

def plot_combined_qubit(ax, qubit_label):
    stats_q1 = get_stats('q1', qubit_label)
    stats_q2 = get_stats('q2', qubit_label)

    if not stats_q1 and not stats_q2:
        ax.text(0.5, 0.5, f"No data for Qubit-{qubit_label}",
                transform=ax.transAxes, ha='center', va='center')
        return

    max_y_vals = []

    # --- Plot Q1 (Meyer-Wallach) ---
    if stats_q1:
        # Train Q1
        if stats_q1['train_mean'] is not None:
            ep_tr = np.arange(1, stats_q1['n_epochs_train'] + 1)
            ax.plot(ep_tr, stats_q1['train_mean'], label='Q1 Train (MW)', color=COLORS['q1_train'], lw=1.8)
            ax.fill_between(ep_tr, stats_q1['train_mean'] - stats_q1['train_std'], 
                            stats_q1['train_mean'] + stats_q1['train_std'], color=COLORS['q1_train'], alpha=0.15)
        # Test Q1
        ep_te = np.arange(1, stats_q1['n_epochs_test'] + 1)
        ax.plot(ep_te, stats_q1['test_mean'], label='Q1 Test (MW)', color=COLORS['q1_test'], lw=1.8)
        ax.fill_between(ep_te, stats_q1['test_mean'] - stats_q1['test_std'], 
                        stats_q1['test_mean'] + stats_q1['test_std'], color=COLORS['q1_test'], alpha=0.15)
        
        max_y_vals.append(stats_q1['max_y'])

    # --- Plot Q2 (Scott Order-2) ---
    if stats_q2:
        # Train Q2
        if stats_q2['train_mean'] is not None:
            ep_tr = np.arange(1, stats_q2['n_epochs_train'] + 1)
            ax.plot(ep_tr, stats_q2['train_mean'], label='Q2 Train (Scott-2)', color=COLORS['q2_train'], lw=1.8)
            ax.fill_between(ep_tr, stats_q2['train_mean'] - stats_q2['train_std'], 
                            stats_q2['train_mean'] + stats_q2['train_std'], color=COLORS['q2_train'], alpha=0.15)
        # Test Q2
        ep_te = np.arange(1, stats_q2['n_epochs_test'] + 1)
        ax.plot(ep_te, stats_q2['test_mean'], label='Q2 Test (Scott-2)', color=COLORS['q2_test'], lw=1.8)
        ax.fill_between(ep_te, stats_q2['test_mean'] - stats_q2['test_std'], 
                        stats_q2['test_mean'] + stats_q2['test_std'], color=COLORS['q2_test'], alpha=0.15)
        
        max_y_vals.append(stats_q2['max_y'])

    # --- Aesthetics & Formatting ---
    title = f"{qubit_label}-Qubit Circuits" if qubit_label != "Mix" else "All Circuits Mix"
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Epochs', fontsize=11)
    ax.set_ylabel('MSE Loss', fontsize=11)
    
    # Ambil x_lim dinamis
    max_epochs = 0
    if stats_q1: max_epochs = max(max_epochs, stats_q1['n_epochs_test'])
    if stats_q2: max_epochs = max(max_epochs, stats_q2['n_epochs_test'])
    if max_epochs > 0:
        ax.set_xlim(0, max_epochs)
    
    # Set y_lim secara dinamis berdasarkan nilai maksimum Q1/Q2 setelah epoch pertama
    if max_y_vals and max(max_y_vals) > 0:
        ax.set_ylim(0, max(max_y_vals) * 1.2)
        
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='upper right', frameon=True, fontsize=8, edgecolor='black', ncol=2)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(" Plotting FUSION COMBINED Q1 & Q2 training curves dengan 10-seed band...")
    
    # Setup Grid 2x2
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for i, q in enumerate(QUBITS):
        plot_combined_qubit(axes[i], q)
        
    fig.suptitle("Fusion Combined Training Curves (Q1 & Q2)", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96]) # Menyesuaikan spasi agar suptitle tidak tumpang tindih
    
    output_file = os.path.join(OUTPUT_DIR, "losscurve_fusion_combined_q1_q2.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f" Saved to: {output_file}")

if __name__ == '__main__':
    main()