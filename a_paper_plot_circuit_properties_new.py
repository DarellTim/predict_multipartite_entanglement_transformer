
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def calculate_depth(circuit_ops, num_qubits):
    """Compute circuit depth from raw circuit_ops (gate format [type, q_a, q_b])."""
    depths = [0] * num_qubits
    for op in circuit_ops:
        if op[0] == 1:
            depths[op[1]] += 1
        elif op[0] == 2:
            max_d = max(depths[op[1]], depths[op[2]]) + 1
            depths[op[1]] = depths[op[2]] = max_d
    return max(depths) if depths else 0


def load_data(metric_type):
    """
    metric_type:
      'Q1' -> Graph_Entanglement / list_ent.pkl
      '2'  -> Graph_Scott2 / list_scott2.pkl
      'L'  -> Graph_Scott2 / list_lentropy.pkl
    """
    base_dir, qubits, all_data = "GeneratedCircuits", [4, 5, 6], []

    if metric_type == 'Q1':
        folder_name, file_name = "Graph_Entanglement", "list_ent.pkl"
    elif metric_type == 'L':
        folder_name, file_name = "Graph_Scott2", "list_lentropy.pkl"
    else:
        folder_name, file_name = f"Graph_Scott{metric_type}", f"list_scott{metric_type}.pkl"

    for q in qubits:
        folder = os.path.join(base_dir, f"qubit-{q}", folder_name)
        circuit_path = os.path.join(folder, "list_circuit.pkl")
        val_path = os.path.join(folder, file_name)

        if not os.path.exists(circuit_path) or not os.path.exists(val_path):
            print(f"   {circuit_path} atau {val_path} tidak ada, skip qubit-{q}")
            continue

        with open(circuit_path, 'rb') as f:
            circuits = pickle.load(f)
        with open(val_path, 'rb') as f:
            vals = pickle.load(f)

        for i, circ in enumerate(circuits):
            metric_val = float(vals[i][2])
            all_data.append({
                'Qubit': q,
                'Total_Gates': len(circ),
                'Depth': calculate_depth(circ, q),
                'U3_Gates': sum(1 for op in circ if op[0] == 1),
                'Metric_Value': metric_val
            })

    return pd.DataFrame(all_data)


def main():
    print(" Mengumpulkan data sirkuit dan metrik (3 metrics x 3 properties)...")

    plt.style.use('bmh')

    # 3 rows x 3 cols
    fig, axes = plt.subplots(3, 3, figsize=(15, 13))

    qubits = [4, 5, 6]
    colors = {4: '#0C4B8E', 5: '#E14D2A', 6: '#008B74'}
    labels = {4: '4 qubits', 5: '5 qubits', 6: '6 qubits'}

    # (metric_id, display_label, ylim_max)
    metrics_config = [
        ('Q1', r'$Q_1$', 0.7),
        ('2',  r'$Q_2$', 0.7),
        ('L',  r'$Q_L$', 0.5),  # qL range lebih sempit (max ~0.44)
    ]

    def plot_trend(ax, df, x_col, xlabel, ylabel, ylim_max):
        for q in qubits:
            df_q = df[df['Qubit'] == q]
            if df_q.empty:
                continue
            grouped = df_q.groupby(x_col)['Metric_Value'].agg(['mean', 'std']).reset_index()
            ax.plot(grouped[x_col], grouped['mean'],
                    color=colors[q], label=labels[q], linewidth=2.0)
            ax.fill_between(
                grouped[x_col],
                grouped['mean'] - grouped['std'].fillna(0),
                grouped['mean'] + grouped['std'].fillna(0),
                color=colors[q], alpha=0.2
            )

        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_ylim(0, ylim_max)
        ax.grid(True, linestyle='--', linewidth=0.7, alpha=0.5)

    for row_idx, (metric_id, ylabel, ylim_max) in enumerate(metrics_config):
        df = load_data(metric_id)
        if df.empty:
            print(f" Data untuk {ylabel} kosong, lewati baris ini.")
            continue
        print(f" {ylabel}: N={len(df)}, range=[{df['Metric_Value'].min():.4f}, {df['Metric_Value'].max():.4f}]")

        plot_trend(axes[row_idx, 0], df, 'Total_Gates', 'gate count', ylabel, ylim_max)
        plot_trend(axes[row_idx, 1], df, 'Depth', 'circuit depth', ylabel, ylim_max)
        plot_trend(axes[row_idx, 2], df, 'U3_Gates', 'number of U3 gates', ylabel, ylim_max)

    # Legend di atas
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=14)

    plt.tight_layout()
    plt.subplots_adjust(top=0.96)

    output_name = 'Plot_Combined_3x3_Metrics_with_qL.png'
    plt.savefig(output_name, dpi=300, bbox_inches='tight')
    print(f" finished: {output_name}")


if __name__ == '__main__':
    main()