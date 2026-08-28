import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def calculate_depth(circuit_ops, num_qubits):

    depths = [0] * num_qubits
    for op in circuit_ops:
        if op[0] == 1:
            depths[op[1]] += 1
        elif op[0] == 2:
            max_d = max(depths[op[1]], depths[op[2]]) + 1
            depths[op[1]] = depths[op[2]] = max_d
    return max(depths) if depths else 0

def load_data(metric_type):
    """(Q1, Scott2, Scott3, Scott4)"""
    base_dir, qubits, all_data = "GeneratedCircuits", [4, 5, 6], []
    

    if metric_type == 'Q1':
        folder_name, file_name = "Graph_Entanglement", "list_ent.pkl"
    else:
        folder_name, file_name = f"Graph_Scott{metric_type}", f"list_scott{metric_type}.pkl"

    for q in qubits:
        folder = os.path.join(base_dir, f"qubit-{q}", folder_name)
        circuit_path = os.path.join(folder, "list_circuit.pkl")
        val_path = os.path.join(folder, file_name)
        
        if not os.path.exists(circuit_path) or not os.path.exists(val_path): 
            continue
            
        with open(circuit_path, 'rb') as f: circuits = pickle.load(f)
        with open(val_path, 'rb') as f: vals = pickle.load(f)
        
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
    print(" Mengumpulkan semua data sirkuit dan metrik...")
    
    plt.style.use('bmh')

    fig, axes = plt.subplots(4, 3, figsize=(15, 18)) 
    
    qubits = [4, 5, 6]
    colors, labels = {4: '#0C4B8E', 5: '#E14D2A', 6: '#008B74'}, {4: '4 qubits', 5: '5 qubits', 6: '6 qubits'}
    
    metrics_config = [
        ('Q1', r'$Q_1$'),
        ('2', r'$Q_2$'),
        ('3', r'$Q_3$'),
        ('4', r'$Q_4$')
    ]
    
    def plot_trend(ax, df, x_col, xlabel, ylabel):
        for q in qubits:
            df_q = df[df['Qubit'] == q]
            if df_q.empty: continue
            grouped = df_q.groupby(x_col)['Metric_Value'].agg(['mean', 'std']).reset_index()
            ax.plot(grouped[x_col], grouped['mean'], color=colors[q], label=labels[q], linewidth=2.0)
            ax.fill_between(grouped[x_col], grouped['mean'] - grouped['std'].fillna(0), 
                             grouped['mean'] + grouped['std'].fillna(0), color=colors[q], alpha=0.2)
                             
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_ylim(0, 0.7)
        ax.grid(True, linestyle='--', linewidth=0.7, alpha=0.5)

    for row_idx, (metric_id, ylabel) in enumerate(metrics_config):
        df = load_data(metric_id)
        if df.empty:
            print(f" Data untuk {ylabel} kosong, lewati baris ini.")
            continue
            
        plot_trend(axes[row_idx, 0], df, 'Total_Gates', 'gate count', ylabel)
        plot_trend(axes[row_idx, 1], df, 'Depth', 'circuit depth', ylabel)
        plot_trend(axes[row_idx, 2], df, 'U3_Gates', 'number of U3 gates', ylabel)

    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='upper center', ncol=3, 
               bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=14)
  
    plt.tight_layout()
    plt.subplots_adjust(top=0.96) 
    
    output_name = 'Plot_Combined_4x3_Metrics.png'
    plt.savefig(output_name, dpi=300, bbox_inches='tight')
    print(f" ffinsihed {output_name}")

if __name__ == '__main__':
    main()