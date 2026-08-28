
import os
import sys
import pickle
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


BASE_DIR = "GeneratedCircuits"
OUTPUT_DIR = "a_results_generation"


def compute_topological_params(circuit_ops, num_qubits):
    """
    Compute topological parameters dari list-of-list circuit format.
    
    Format circuit_ops: list of [gate_type, q1, q2]
        gate_type 1 = U3 (single qubit, only q1 used)
        gate_type 2 = CZ (two qubit, q1 dan q2)
    
    Returns dict: {R_CZ, R_U3, D, N_total, N_CZ, N_U3, adj_matrix}
    """
    n_total = len(circuit_ops)
    if n_total == 0:
        return None
    
    n_u3 = 0
    n_cz = 0
    edges = set()
    adj_matrix = np.zeros((num_qubits, num_qubits), dtype=np.float32)
    
    for op in circuit_ops:
        try:
            if op[0] == 1:  # U3
                n_u3 += 1
            elif op[0] == 2:  # CZ
                n_cz += 1
                q1, q2 = int(op[1]), int(op[2])
                if q1 < num_qubits and q2 < num_qubits:
                    edge = tuple(sorted([q1, q2]))
                    edges.add(edge)
                    adj_matrix[q1, q2] += 1
                    adj_matrix[q2, q1] += 1
        except Exception:
            continue
    
    R_CZ = n_cz / n_total
    R_U3 = n_u3 / n_total
    
    # Connectivity density 
    n_edges = len(edges)
    D = 2 * n_edges / (num_qubits * (num_qubits - 1)) if num_qubits > 1 else 0.0
    
    # Normalize adjacency matrix to be probability of pair occurrence
    if n_cz > 0:
        adj_matrix /= n_cz
    
    return {
        'R_CZ': R_CZ,
        'R_U3': R_U3,
        'D': D,
        'N_total': n_total,
        'N_CZ': n_cz,
        'N_U3': n_u3,
        'adj_matrix': adj_matrix,
    }


def load_circuits_and_metrics(qubit_label):
    """Load circuit list-of-list + Q1, Q2 ground truth values"""
    print(f"\n Loading data for qubit-{qubit_label}...")
    
    # Load circuits dari Graph_Entanglement folder 
    folder_q1 = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Entanglement"
    with open(os.path.join(folder_q1, 'list_circuit.pkl'), 'rb') as f:
        circuits = pickle.load(f)
    
    # Load Q1 (Meyer-Wallach)
    with open(os.path.join(folder_q1, 'list_ent.pkl'), 'rb') as f:
        labels_q1 = pickle.load(f)
    Q1 = np.array([item[2] for item in labels_q1], dtype=np.float32)
    
    # Load Q2 (Scott-2)
    folder_q2 = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Scott2"
    with open(os.path.join(folder_q2, 'list_scott2.pkl'), 'rb') as f:
        labels_q2 = pickle.load(f)
    Q2 = np.array([item[2] for item in labels_q2], dtype=np.float32)
    
    print(f"   Total circuits: {len(circuits)}")
    print(f"   Q1 range: [{Q1.min():.4f}, {Q1.max():.4f}], mean={Q1.mean():.4f}")
    print(f"   Q2 range: [{Q2.min():.4f}, {Q2.max():.4f}], mean={Q2.mean():.4f}")
    
    return circuits, Q1, Q2


def compute_all_topology(circuits, num_qubits):
    """Compute topological params untuk semua circuits"""
    print(f"\n🔧 Computing topological parameters for {len(circuits)} circuits...")
    all_topo = []
    for c in circuits:
        topo = compute_topological_params(c, num_qubits)
        all_topo.append(topo)
    print(f"   ✓ Done")
    return all_topo

def partition_into_9_squares(values_x, values_y):

  
    x_q33 = np.percentile(values_x, 33.33)
    x_q67 = np.percentile(values_x, 66.67)
    y_q33 = np.percentile(values_y, 33.33)
    y_q67 = np.percentile(values_y, 66.67)
    
    x_bin = np.zeros(len(values_x), dtype=int)
    x_bin[(values_x >= x_q33) & (values_x < x_q67)] = 1
    x_bin[values_x >= x_q67] = 2
    
    y_bin = np.zeros(len(values_y), dtype=int)
    y_bin[(values_y >= y_q33) & (values_y < y_q67)] = 1
    y_bin[values_y >= y_q67] = 2
    
    square_idx = y_bin * 3 + x_bin
    
    bounds = {
        'x': [float(values_x.min()), float(x_q33), float(x_q67), float(values_x.max())],
        'y': [float(values_y.min()), float(y_q33), float(y_q67), float(values_y.max())],
    }
    return square_idx, bounds


def compute_signatures_per_square(square_idx, all_topo):

    signatures = {}
    
    for sq_id in range(9):
        mask = (square_idx == sq_id)
        if mask.sum() == 0:
            signatures[f'square_{sq_id}'] = None
            continue
        
        topo_subset = [all_topo[i] for i in np.where(mask)[0]]
        
        R_CZ_vals = np.array([t['R_CZ'] for t in topo_subset])
        R_U3_vals = np.array([t['R_U3'] for t in topo_subset])
        D_vals = np.array([t['D'] for t in topo_subset])
        N_vals = np.array([t['N_total'] for t in topo_subset])
        
        # Average adjacency matrix
        adj_mats = np.stack([t['adj_matrix'] for t in topo_subset], axis=0)
        avg_adj = adj_mats.mean(axis=0)
        
        signatures[f'square_{sq_id}'] = {
            'count': int(mask.sum()),
            'R_CZ_mean': float(R_CZ_vals.mean()),
            'R_CZ_std': float(R_CZ_vals.std()),
            'R_U3_mean': float(R_U3_vals.mean()),
            'R_U3_std': float(R_U3_vals.std()),
            'D_mean': float(D_vals.mean()),
            'D_std': float(D_vals.std()),
            'N_total_mean': float(N_vals.mean()),
            'N_total_std': float(N_vals.std()),
            'adj_matrix': avg_adj.tolist(),  # for JSON
        }
    
    return signatures


def plot_scatter_with_squares(values_x, values_y, bounds, save_path,
                              metric_x='Q1', metric_y='Q2'):
    """Scatter Q1 × Q2 dengan grid lines untuk 9-square partition"""
    fig, ax = plt.subplots(figsize=(8, 7))
    
    hb = ax.hexbin(values_x, values_y, gridsize=40, cmap='viridis', mincnt=1)
    cb = plt.colorbar(hb, ax=ax)
    cb.set_label('Number of circuits', fontsize=11)
    
    # Vertical lines (Q1 boundaries)
    for x_val in bounds['x'][1:3]:
        ax.axvline(x=x_val, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    
    # Horizontal lines (Q2 boundaries)
    for y_val in bounds['y'][1:3]:
        ax.axhline(y=y_val, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    
    # Roman numeral labels
    roman = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX']
    for i, r in enumerate(roman):
        col = i % 3
        row = i // 3
        x_center = (bounds['x'][col] + bounds['x'][col + 1]) / 2
        y_center = (bounds['y'][row] + bounds['y'][row + 1]) / 2
        ax.text(x_center, y_center, r, fontsize=14, fontweight='bold',
                color='white', ha='center', va='center',
                bbox=dict(boxstyle='circle', facecolor='black', alpha=0.5))
    
    ax.set_xlabel(f'${metric_x}$ (Meyer–Wallach)', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'${metric_y}$ (Scott Order-2)', fontsize=12, fontweight='bold')
    ax.set_title(f'${metric_x}$ × ${metric_y}$ Space — 9-Square Partitioning',
                 fontsize=13, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {save_path}")


def plot_9_square_adjacency(signatures, save_path, num_qubits, qubit_label):

    fig = plt.figure(figsize=(14, 13))
    gs = gridspec.GridSpec(3, 3, hspace=0.55, wspace=0.45)
    
    # Layout (top to bottom = high Q2 to low Q2)
    layout = {
        (0, 0): 6,  # VII (high Q2, low Q1)
        (0, 1): 7,  # VIII
        (0, 2): 8,  # IX
        (1, 0): 3,  # IV
        (1, 1): 4,  # V
        (1, 2): 5,  # VI
        (2, 0): 0,  # I (low Q2, low Q1)
        (2, 1): 1,  # II
        (2, 2): 2,  # III
    }
    roman = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX']
    
    # Find global vmax for consistent colormap
    vmax = 0
    for sig_key in signatures:
        if signatures[sig_key] is not None:
            adj_max = np.max(signatures[sig_key]['adj_matrix'])
            vmax = max(vmax, adj_max)
    if vmax == 0:
        vmax = 1
    
    for (grid_r, grid_c), sq_id in layout.items():
        ax = fig.add_subplot(gs[grid_r, grid_c])
        sig = signatures[f'square_{sq_id}']
        
        if sig is None:
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12)
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        
        adj_mat = np.array(sig['adj_matrix'])
        im = ax.imshow(adj_mat, cmap='Blues', vmin=0, vmax=vmax)
        
        # Title with stats
        title = f"{roman[sq_id]} (n={sig['count']})"
        ax.set_title(title, fontsize=12, fontweight='bold')
        
        # Stats panel below
        textstr = (
            f"$R_{{CZ}}$ = {sig['R_CZ_mean']:.2f} ± {sig['R_CZ_std']:.2f}\n"
            f"$D$ = {sig['D_mean']:.2f} ± {sig['D_std']:.2f}\n"
            f"$N_{{gates}}$ = {sig['N_total_mean']:.0f} ± {sig['N_total_std']:.0f}"
        )
        ax.text(0.5, -0.25, textstr, transform=ax.transAxes,
                fontsize=9, va='top', ha='center',
                bbox=dict(boxstyle='round', facecolor='lightyellow',
                          alpha=0.9, edgecolor='gray'))
        
        ax.set_xticks(range(num_qubits))
        ax.set_yticks(range(num_qubits))
        ax.set_xticklabels(range(num_qubits), fontsize=8)
        ax.set_yticklabels(range(num_qubits), fontsize=8)
    
    # Global colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax, label='Pair connection probability')
    
    fig.suptitle(f'Topological Signature: $A_{{adj-M}}$ per Square (Qubit-{qubit_label})\n'
                 f'(adapted from Zhang et al. 2025 Figure 5)',
                 fontsize=13, fontweight='bold', y=0.995)
    
    fig.text(0.5, 0.01, '$Q_1$ →   (low | mid | high)',
             ha='center', fontsize=11, fontweight='bold')
    fig.text(0.01, 0.5, '$Q_2$ →   (low | mid | high)',
             va='center', rotation='vertical', fontsize=11, fontweight='bold')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_topology_summary_bars(signatures, save_path, qubit_label):
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    sq_ids = list(range(9))
    roman = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX']
    
    R_CZ_means = []
    R_CZ_stds = []
    D_means = []
    D_stds = []
    
    for sq_id in sq_ids:
        sig = signatures[f'square_{sq_id}']
        if sig is not None:
            R_CZ_means.append(sig['R_CZ_mean'])
            R_CZ_stds.append(sig['R_CZ_std'])
            D_means.append(sig['D_mean'])
            D_stds.append(sig['D_std'])
        else:
            R_CZ_means.append(0)
            R_CZ_stds.append(0)
            D_means.append(0)
            D_stds.append(0)
    
    # R_CZ bar chart
    axes[0].bar(roman, R_CZ_means, yerr=R_CZ_stds, color='steelblue',
                alpha=0.8, capsize=4, edgecolor='black')
    axes[0].set_ylabel('$R_{CZ}$ (CZ gate ratio)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Square', fontsize=12, fontweight='bold')
    axes[0].set_title('CZ Gate Ratio per Square', fontsize=13, fontweight='bold')
    axes[0].grid(True, linestyle='--', alpha=0.3, axis='y')
    
    # D bar chart
    axes[1].bar(roman, D_means, yerr=D_stds, color='coral',
                alpha=0.8, capsize=4, edgecolor='black')
    axes[1].set_ylabel('$D$ (connectivity density)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Square', fontsize=12, fontweight='bold')
    axes[1].set_title('Connectivity Density per Square', fontsize=13, fontweight='bold')
    axes[1].grid(True, linestyle='--', alpha=0.3, axis='y')
    
    fig.suptitle(f'Topological Parameters per Square (Qubit-{qubit_label})',
                 fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: {save_path}")


def analyze_qubit(qubit_label):
    print(f"\n{'='*70}")
    print(f" TOPOLOGICAL ANALYSIS — Qubit-{qubit_label}")
    print(f"{'='*70}")
    
    # Determine qubit count for adjacency matrix
    if qubit_label == "Mix":
        num_qubits_adj = 6  # max for adjacency padding
    else:
        num_qubits_adj = int(qubit_label)
    
    # Load data
    circuits, Q1, Q2 = load_circuits_and_metrics(qubit_label)
    
    # Compute topology
    all_topo = compute_all_topology(circuits, num_qubits_adj)
    
    # Output dir
    save_dir = f"{OUTPUT_DIR}/qubit-{qubit_label}"
    os.makedirs(save_dir, exist_ok=True)
    
    # Partition into 9 squares
    print(f"\n Partitioning Q1 × Q2 space into 9 squares...")
    square_idx, bounds = partition_into_9_squares(Q1, Q2)
    
    # Print partition info
    print(f"   Q1 boundaries: {[f'{b:.3f}' for b in bounds['x']]}")
    print(f"   Q2 boundaries: {[f'{b:.3f}' for b in bounds['y']]}")
    
    # Compute signatures per square
    signatures = compute_signatures_per_square(square_idx, all_topo)
    
    # Print summary
    print(f"\n Square populations:")
    roman = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX']
    for sq_id in range(9):
        sig = signatures[f'square_{sq_id}']
        if sig:
            print(f"   {roman[sq_id]:<5} (sq{sq_id}): n={sig['count']:>4d} | "
                  f"R_CZ={sig['R_CZ_mean']:.3f}±{sig['R_CZ_std']:.3f} | "
                  f"D={sig['D_mean']:.3f}±{sig['D_std']:.3f}")
    
    # Save signatures JSON (for generator use)
    json_data = {
        'qubit_label': qubit_label,
        'num_qubits': num_qubits_adj,
        'metric_pair': 'Q1_vs_Q2',
        'bounds': bounds,
        'signatures': signatures,
    }
    json_path = os.path.join(save_dir, "a_topological_signatures_q1q2.json")
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"\n Signatures JSON: {json_path}")
    
    topo_data = {
        'topology': all_topo,
        'Q1': Q1,
        'Q2': Q2,
        'square_idx': square_idx,
    }
    topo_path = os.path.join(save_dir, "a_all_topology_q1q2.pkl")
    with open(topo_path, 'wb') as f:
        pickle.dump(topo_data, f)
    print(f" Raw topology PKL: {topo_path}")
    
    # Generate plots
    print(f"\n Generating plots...")
    
    plot_scatter_with_squares(
        Q1, Q2, bounds,
        os.path.join(save_dir, "a_q1q2_scatter_with_squares.png")
    )
    
    plot_9_square_adjacency(
        signatures,
        os.path.join(save_dir, "a_q1q2_9square_adjacency.png"),
        num_qubits_adj, qubit_label
    )
    
    plot_topology_summary_bars(
        signatures,
        os.path.join(save_dir, "a_q1q2_topology_bars.png"),
        qubit_label
    )
    
    print(f"\n Qubit-{qubit_label} analysis complete!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qubit", type=str, default="6",
                        choices=["4", "5", "6", "Mix", "all"])
    args = parser.parse_args()
    
    if args.qubit == "all":
        for q in ["4", "5", "6", "Mix"]:
            try:
                analyze_qubit(q)
            except Exception as e:
                print(f"\n Error processing qubit-{q}: {e}")
                import traceback
                traceback.print_exc()
    else:
        analyze_qubit(args.qubit)
    
    print(f"\n finished")
    print(f"   Output directory: {OUTPUT_DIR}/")


if __name__ == '__main__':
    main()