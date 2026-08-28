
import os
import sys
import time
import pickle
import csv
import numpy as np
import torch
from itertools import combinations
from qiskit import QuantumCircuit
from qiskit.quantum_info import partial_trace, Statevector
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_transformer import TransformerPredictor


TARGET_QUBIT = 6
N_CIRCUITS_LIST = [10, 50, 100, 500, 1000]
NUM_SAMPLES = 5000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"

METRIC = 'q2'
ORDER_M = 2
GRAPH_FOLDER = 'Graph_Scott2'
MODEL_DIR = "a_Model_Scott2_Q2"
OUTPUT_DIR = "a_results_q2"

USE_SEED = 0


class EvalArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = False
    dropratio = 0.0


def compute_scott_qiskit(circuit_ops, num_qubits, m, num_samples=5000):
    """
    Scott Order-m: Q_m = (D^m / (D^m - 1)) * (1 - <Tr(rho_S^2)>_{|S|=m})
    D = 2 (single qubit dim)
    """
    if num_qubits < m + 1:
        return 0.0  # n=m: trivial
    
    D = 2
    prefactor = (D**m) / (D**m - 1)
    
    # All m-subsets
    all_subsets = list(combinations(range(num_qubits), m))
    
    purity_sum = 0.0
    valid = 0
    
    for _ in range(num_samples):
        qc = QuantumCircuit(num_qubits)
        for op in circuit_ops:
            try:
                if op[0] == 1:
                    target = op[1]
                    theta, phi, lam = np.random.uniform(0, 2*np.pi, 3)
                    qc.u(theta, phi, lam, target)
                elif op[0] == 2:
                    qc.cz(op[1], op[2])
            except Exception:
                continue
        
        try:
            state = Statevector.from_instruction(qc)
            purity_avg = 0.0
            for subset in all_subsets:
                trace_out = [j for j in range(num_qubits) if j not in subset]
                rho = partial_trace(state, trace_out)
                purity_avg += np.real(np.trace(rho.data @ rho.data))
            purity_avg /= len(all_subsets)
            
            Q = prefactor * (1 - purity_avg)
            purity_sum += Q
            valid += 1
        except Exception:
            pass
    
    return purity_sum / valid if valid else 0.0


def predict_transformer(model, graphs_batch, adjs_batch):
    ops = torch.tensor(np.array(graphs_batch), dtype=torch.float32).to(DEVICE)
    adjs = torch.tensor(np.array(adjs_batch), dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        preds = model(ops, adjs).cpu().numpy()
    return preds


def benchmark(qubit_label):
    print(f" INFERENCE SPEED — Scott Order-{ORDER_M}")
    print(f"   Device: {DEVICE}, Qubit: {qubit_label}")
    print(f"   N circuits: {N_CIRCUITS_LIST}, Samples: {NUM_SAMPLES}\n")
    
    folder = f"{BASE_DIR}/qubit-{qubit_label}/{GRAPH_FOLDER}"
    with open(os.path.join(folder, 'list_circuit.pkl'), 'rb') as f:
        circuits = pickle.load(f)
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    
    qubit_dir = f"{BASE_DIR}/qubit-{qubit_label}"
    with open(os.path.join(qubit_dir, f"a_test_indices_{METRIC}.pkl"), 'rb') as f:
        test_idx = pickle.load(f)
    
    model = TransformerPredictor(EvalArgs()).to(DEVICE)
    model_path = f"{MODEL_DIR}/qubit-{qubit_label}/a_model_seed{USE_SEED}.pth"
    if not os.path.exists(model_path):
        print(f" Model tidak ada: {model_path}")
        return
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()
    
    results = []
    
    for N in N_CIRCUITS_LIST:
        print(f"\n N = {N} circuits")
        sample_idx = test_idx[:N]
        sample_circuits = [circuits[i] for i in sample_idx]
        sample_graphs = [graphs[i] for i in sample_idx]
        sample_adjs = [adjs[i] for i in sample_idx]
        
        if N == N_CIRCUITS_LIST[0]:
            _ = predict_transformer(model, sample_graphs, sample_adjs)
        
        t_start = time.time()
        preds = predict_transformer(model, sample_graphs, sample_adjs)
        t_transformer = time.time() - t_start
        print(f" Transformer: {t_transformer*1000:.2f} ms")
        
        t_start = time.time()
        np.random.seed(42)
        for c in sample_circuits:
            _ = compute_scott_qiskit(c, int(qubit_label), ORDER_M, num_samples=NUM_SAMPLES)
        t_qiskit = time.time() - t_start
        print(f"   Qiskit:      {t_qiskit:.2f} s")
        
        speedup = t_qiskit / t_transformer
        print(f"    Speedup: {speedup:.0f}×")
        
        results.append({
            'N': N,
            't_transformer_s': t_transformer,
            't_qiskit_s': t_qiskit,
            'speedup': speedup,
        })
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = f"{OUTPUT_DIR}/a_{METRIC}_inference_speed.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\n Saved: {csv_path}")
    
    plt.figure(figsize=(10, 6))
    Ns = [r['N'] for r in results]
    t_trans = [r['t_transformer_s']*1000 for r in results]
    t_qis = [r['t_qiskit_s']*1000 for r in results]
    
    plt.loglog(Ns, t_trans, 'o-', color='#1F77B4', label='Transformer (GPU)',
               linewidth=2.5, markersize=10)
    plt.loglog(Ns, t_qis, 's-', color='#D62728', label='Qiskit Simulation',
               linewidth=2.5, markersize=10)
    
    for r in results:
        plt.annotate(f"{r['speedup']:.0f}×",
                     xy=(r['N'], r['t_qiskit_s']*1000),
                     xytext=(0, 8), textcoords='offset points',
                     ha='center', fontsize=9, color='#D62728', fontweight='bold')
    
    plt.xlabel('Number of circuits', fontsize=13, fontweight='bold')
    plt.ylabel('Time (ms)', fontsize=13, fontweight='bold')
    plt.title(f'Inference Speed Comparison Scott Order-{ORDER_M} ({qubit_label}-qubit)',
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=12, frameon=True)
    plt.grid(True, linestyle='--', alpha=0.4, which='both')
    plt.tight_layout()
    plot_path = f"{OUTPUT_DIR}/a_{METRIC}_inference_speed.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" Plot saved: {plot_path}")
    
    avg_speedup = np.mean([r['speedup'] for r in results])
    print(f"\n Average speedup: {avg_speedup:.0f}×")


def main():
    benchmark(str(TARGET_QUBIT))


if __name__ == '__main__':
    main()