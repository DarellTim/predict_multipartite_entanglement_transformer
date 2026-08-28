
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

SEEDS = list(range(0, 10000, 1000))
MODEL_DIR = "a_Model_Scott2_Q2"
OUTPUT_DIR = "a_results_q2"
METRIC = 'q2'
DISPLAY_NAME = 'Scott Order-2'
QUBITS = ["4", "5", "6", "Mix"]


def load_histories(qubit_label):
    histories = []
    for seed in SEEDS:
        path = f"{MODEL_DIR}/qubit-{qubit_label}/a_history_seed{seed}.pkl"
        if os.path.exists(path):
            with open(path, 'rb') as f:
                histories.append(pickle.load(f))
    return histories


def plot_qubit_loss(ax, qubit_label):
    histories = load_histories(qubit_label)
    if not histories:
        ax.text(0.5, 0.5, f"No data for Qubit-{qubit_label}",
                transform=ax.transAxes, ha='center', va='center')
        return
    
    n_epochs = len(histories[0]['train_loss'])
    epochs = np.arange(1, n_epochs + 1)
    
    train_matrix = np.array([h['train_loss'] for h in histories])
    test_matrix = np.array([h['test_loss'] for h in histories])
    
    train_mean = train_matrix.mean(axis=0)
    train_std = train_matrix.std(axis=0)
    test_mean = test_matrix.mean(axis=0)
    test_std = test_matrix.std(axis=0)
    
    color_train = '#1F449C'
    color_test = '#D01C1F'
    
    ax.plot(epochs, train_mean, label='Training loss', color=color_train, lw=1.8)
    ax.fill_between(epochs, train_mean - train_std, train_mean + train_std,
                    color=color_train, alpha=0.2)
    ax.plot(epochs, test_mean, label='Testing loss', color=color_test, lw=1.8)
    ax.fill_between(epochs, test_mean - test_std, test_mean + test_std,
                    color=color_test, alpha=0.2)
    
    title = f"{qubit_label}-Qubit Circuits" if qubit_label != "Mix" else "All Circuits Mix"
    ax.set_title(f"{title} ({DISPLAY_NAME})", fontsize=12, fontweight='bold')
    ax.set_xlabel('Epochs', fontsize=11)
    ax.set_ylabel('MSE', fontsize=11)
    ax.set_xlim(0, n_epochs)
    
    if n_epochs > 1:
        max_y = max(train_matrix[:, 1:].max(), test_matrix[:, 1:].max())
        ax.set_ylim(0, max_y * 1.2)
    
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='upper right', frameon=True, fontsize=10, edgecolor='black')


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Plotting {DISPLAY_NAME} loss curves...")
    
    valid_qubits = [q for q in QUBITS if os.path.exists(f"{MODEL_DIR}/qubit-{q}")]
    
    n_panels = len(valid_qubits)
    if n_panels == 4:
        rows, cols = 2, 2
    elif n_panels == 3:
        rows, cols = 1, 3
    else:
        rows, cols = 1, n_panels
    
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 5*rows))
    if n_panels == 1:
        axes = [axes]
    else:
        axes = np.array(axes).flatten()
    
    for i, q in enumerate(valid_qubits):
        plot_qubit_loss(axes[i], q)
    
    plt.tight_layout()
    output_file = os.path.join(OUTPUT_DIR, f"a_{METRIC}_loss_curves.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" Saved: {output_file}")


if __name__ == '__main__':
    main()