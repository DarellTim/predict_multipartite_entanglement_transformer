
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

SEEDS = list(range(0, 10000, 1000))
DIR_Q1 = "a_Model_Entanglement_Q1"
DIR_Q2 = "a_Model_Scott2_Q2"
DIR_QL = "a_Model_Lentropy_QL"
OUTPUT_DIR = "a_results_combined"
QUBITS = ["4", "5", "6", "Mix"]

COLORS = {
    'q1_train': '#1F449C',  # Biru tua
    'q1_test':  '#D01C1F',  # Merah tua
    'q2_train': '#2CA02C',  # Hijau
    'q2_test':  '#FF7F0E',  # Oranye
    'qL_train': '#6A0DAD',  # Ungu
    'qL_test':  '#8B4513',  # Coklat
}


def get_stats(model_dir, qubit_label):
    """Load histories dan return mean/std for train & test"""
    histories = []
    for seed in SEEDS:
        path = f"{model_dir}/qubit-{qubit_label}/a_history_seed{seed}.pkl"
        if os.path.exists(path):
            with open(path, 'rb') as f:
                histories.append(pickle.load(f))

    if not histories:
        return None

    n_epochs = len(histories[0]['train_loss'])
    train_matrix = np.array([h['train_loss'] for h in histories])
    test_matrix = np.array([h['test_loss'] for h in histories])

    return {
        'n_epochs': n_epochs,
        'train_mean': train_matrix.mean(axis=0),
        'train_std': train_matrix.std(axis=0),
        'test_mean': test_matrix.mean(axis=0),
        'test_std': test_matrix.std(axis=0),
        'max_y': max(train_matrix[:, 1:].max(), test_matrix[:, 1:].max()) if n_epochs > 1 else 0
    }


def plot_combined_qubit(ax, qubit_label):
    stats_q1 = get_stats(DIR_Q1, qubit_label)
    stats_q2 = get_stats(DIR_Q2, qubit_label)
    stats_qL = get_stats(DIR_QL, qubit_label)

    if not stats_q1 and not stats_q2 and not stats_qL:
        ax.text(0.5, 0.5, f"No data for Qubit-{qubit_label}",
                transform=ax.transAxes, ha='center', va='center')
        return

    max_y_vals = []

    # --- Plot Q1 (Meyer-Wallach) ---
    if stats_q1:
        epochs = np.arange(1, stats_q1['n_epochs'] + 1)
        ax.plot(epochs, stats_q1['train_mean'],
                label='Q1 Train (MW)', color=COLORS['q1_train'], lw=1.8)
        ax.fill_between(epochs, stats_q1['train_mean'] - stats_q1['train_std'],
                        stats_q1['train_mean'] + stats_q1['train_std'],
                        color=COLORS['q1_train'], alpha=0.15)
        ax.plot(epochs, stats_q1['test_mean'],
                label='Q1 Test (MW)', color=COLORS['q1_test'], lw=1.8)
        ax.fill_between(epochs, stats_q1['test_mean'] - stats_q1['test_std'],
                        stats_q1['test_mean'] + stats_q1['test_std'],
                        color=COLORS['q1_test'], alpha=0.15)
        max_y_vals.append(stats_q1['max_y'])

    # --- Plot Q2 (Scott Order-2) ---
    if stats_q2:
        epochs = np.arange(1, stats_q2['n_epochs'] + 1)
        ax.plot(epochs, stats_q2['train_mean'],
                label='Q2 Train (Scott-2)', color=COLORS['q2_train'], lw=1.8)
        ax.fill_between(epochs, stats_q2['train_mean'] - stats_q2['train_std'],
                        stats_q2['train_mean'] + stats_q2['train_std'],
                        color=COLORS['q2_train'], alpha=0.15)
        ax.plot(epochs, stats_q2['test_mean'],
                label='Q2 Test (Scott-2)', color=COLORS['q2_test'], lw=1.8)
        ax.fill_between(epochs, stats_q2['test_mean'] - stats_q2['test_std'],
                        stats_q2['test_mean'] + stats_q2['test_std'],
                        color=COLORS['q2_test'], alpha=0.15)
        max_y_vals.append(stats_q2['max_y'])

    # --- Plot QL (L-entropy) ---
    if stats_qL:
        epochs = np.arange(1, stats_qL['n_epochs'] + 1)
        ax.plot(epochs, stats_qL['train_mean'],
                label='QL Train (L-entropy)', color=COLORS['qL_train'], lw=1.8)
        ax.fill_between(epochs, stats_qL['train_mean'] - stats_qL['train_std'],
                        stats_qL['train_mean'] + stats_qL['train_std'],
                        color=COLORS['qL_train'], alpha=0.15)
        ax.plot(epochs, stats_qL['test_mean'],
                label='QL Test (L-entropy)', color=COLORS['qL_test'], lw=1.8)
        ax.fill_between(epochs, stats_qL['test_mean'] - stats_qL['test_std'],
                        stats_qL['test_mean'] + stats_qL['test_std'],
                        color=COLORS['qL_test'], alpha=0.15)
        max_y_vals.append(stats_qL['max_y'])

    # --- Aesthetics & Formatting ---
    title = f"{qubit_label}-Qubit Circuits" if qubit_label != "Mix" else "All Circuits Mix"
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Epochs', fontsize=11)
    ax.set_ylabel('MSE', fontsize=11)

    # x_lim
    if stats_q1:
        ax.set_xlim(0, stats_q1['n_epochs'])
    elif stats_q2:
        ax.set_xlim(0, stats_q2['n_epochs'])
    elif stats_qL:
        ax.set_xlim(0, stats_qL['n_epochs'])

    # y_lim dinamis (skip epoch 0 yang biasanya lonjak)
    if max_y_vals and max(max_y_vals) > 0:
        ax.set_ylim(0, max(max_y_vals) * 1.2)

    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='upper right', frameon=True, fontsize=7,
              edgecolor='black', ncol=3)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(" Plotting COMBINED Q1, Q2, QL training curves dengan 10-seed band...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, q in enumerate(QUBITS):
        plot_combined_qubit(axes[i], q)

    plt.tight_layout()
    output_file = os.path.join(OUTPUT_DIR, "a_combined_q1_q2_qL_loss_curves.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f" Saved to: {output_file}")


if __name__ == '__main__':
    main()