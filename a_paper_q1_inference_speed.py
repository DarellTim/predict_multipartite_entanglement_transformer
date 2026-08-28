
import os
import sys
import time
import pickle
import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.quantum_info import partial_trace, Statevector
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_transformer import TransformerPredictor


# CONFIG

TARGET_QUBIT = 6
N_CIRCUITS_LIST = [10, 50, 100, 500, 1000]  
NUM_MW_SAMPLES = 5000  

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
MODEL_DIR = "a_Model_Entanglement_Q1"
OUTPUT_DIR = "a_results_q1"

USE_SEED_FOR_INFERENCE = 0 


class EvalArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = False
    dropratio = 0.0

# QISKIT MW GROUND TRUTH (for benchmark)

def compute_mw_qiskit(circuit_ops, num_qubits, num_samples=5000):
    """
    Compute MW dengan Qiskit (sesuai paper Anda).
    Format circuit_ops: list of [gate_type, q1, q2]
    """
    mw_sum = 0.0
    valid = 0
    
    for _ in range(num_samples):
        qc = QuantumCircuit(num_qubits)
        for op in circuit_ops:
            try:
                if op[0] == 1:  # U3
                    target = op[1]
                    theta, phi, lam = np.random.uniform(0, 2*np.pi, 3)
                    qc.u(theta, phi, lam, target)
                elif op[0] == 2:  # CZ
                    qc.cz(op[1], op[2])
            except Exception:
                continue
        
        try:
            state = Statevector.from_instruction(qc)
            purity_sum = 0.0
            for k in range(num_qubits):
                rho_k = partial_trace(state, [j for j in range(num_qubits) if j != k])
                purity_sum += np.real(np.trace(rho_k.data @ rho_k.data))
            Q = 2 * (1 - purity_sum / num_qubits)
            mw_sum += Q
            valid += 1
        except Exception:
            pass
    
    return mw_sum / valid if valid else 0.0

# TRANSFORMER PREDICTION (for benchmark)

def predict_mw_transformer(model, graphs_batch, adjs_batch):
    """Forward pass batch via Transformer"""
    ops = torch.tensor(np.array(graphs_batch), dtype=torch.float32).to(DEVICE)
    adjs = torch.tensor(np.array(adjs_batch), dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        preds = model(ops, adjs).cpu().numpy()
    return preds

# BENCHMARK

def benchmark(qubit_label):
    print(f" INFERENCE SPEED BENCHMARK")
    print(f"   Device: {DEVICE}")
    print(f"   Qubit: {qubit_label}")
    print(f"   N circuits: {N_CIRCUITS_LIST}")
    print(f"   MW samples (for Qiskit): {NUM_MW_SAMPLES}\n")
    
    # Load test set
    folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Entanglement"
    with open(os.path.join(folder, 'list_circuit.pkl'), 'rb') as f:
        circuits = pickle.load(f)  # list-of-list format
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    
    qubit_dir = f"{BASE_DIR}/qubit-{qubit_label}"
    with open(os.path.join(qubit_dir, "a_test_indices_q1.pkl"), 'rb') as f:
        test_idx = pickle.load(f)
    
    # Load model (audit-aligned, seed=0)
    model = TransformerPredictor(EvalArgs()).to(DEVICE)
    model_path = f"{MODEL_DIR}/qubit-{qubit_label}/a_model_seed{USE_SEED_FOR_INFERENCE}.pth"
    if not os.path.exists(model_path):
        print(f"❌ Model tidak ditemukan: {model_path}")
        return
    model.load_state_dict(torch.load(model_path, map_location=DEVICE,
                                      weights_only=True))
    model.eval()
    
    results = []
    
    for N in N_CIRCUITS_LIST:
        print(f"\n N = {N} circuits")
        sample_idx = test_idx[:N]
        
        # Prepare batches
        sample_circuits = [circuits[i] for i in sample_idx]
        sample_graphs = [graphs[i] for i in sample_idx]
        sample_adjs = [adjs[i] for i in sample_idx]
        
        # Warm up GPU
        if N == N_CIRCUITS_LIST[0]:
            _ = predict_mw_transformer(model, sample_graphs, sample_adjs)
        
        # ─── BENCHMARK 1: Transformer (batch) ───
        t_start = time.time()
        preds = predict_mw_transformer(model, sample_graphs, sample_adjs)
        t_transformer = time.time() - t_start
        print(f"   ✓ Transformer: {t_transformer*1000:.2f} ms ({t_transformer/N*1000:.3f} ms/circuit)")
        
        # ─── BENCHMARK 2: Qiskit ground truth ───
        # NOTE: di-batch single-thread untuk fair comparison
        t_start = time.time()
        np.random.seed(42)
        qiskit_results = []
        for c in sample_circuits:
            mw = compute_mw_qiskit(c, qubit_label if isinstance(qubit_label, int) else 6,
                                   num_samples=NUM_MW_SAMPLES)
            qiskit_results.append(mw)
        t_qiskit = time.time() - t_start
        print(f"   ✓ Qiskit:      {t_qiskit:.2f} s ({t_qiskit/N:.3f} s/circuit)")
        
        speedup = t_qiskit / t_transformer
        print(f"   ⚡ Speedup: {speedup:.0f}× (Transformer vs Qiskit)")
        
        results.append({
            'N': N,
            't_transformer_s': t_transformer,
            't_qiskit_s': t_qiskit,
            'speedup': speedup,
        })
    
    # Save results
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = f"{OUTPUT_DIR}/a_q1_inference_speed.csv"
    import csv
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\n Saved: {csv_path}")
    
    # Plot
    plt.figure(figsize=(10, 6))
    Ns = [r['N'] for r in results]
    t_trans = [r['t_transformer_s']*1000 for r in results]  # ms
    t_qis = [r['t_qiskit_s']*1000 for r in results]         # ms
    
    plt.loglog(Ns, t_trans, 'o-', color='#1F77B4', label='Transformer (GPU)',
               linewidth=2.5, markersize=10)
    plt.loglog(Ns, t_qis, 's-', color='#D62728', label='Qiskit Simulation',
               linewidth=2.5, markersize=10)
    
    for r in results:
        plt.annotate(f"{r['speedup']:.0f}×",
                     xy=(r['N'], r['t_qiskit_s']*1000),
                     xytext=(0, 8), textcoords='offset points',
                     ha='center', fontsize=9,
                     color='#D62728', fontweight='bold')
    
    plt.xlabel('Number of circuits', fontsize=13, fontweight='bold')
    plt.ylabel('Time (ms)', fontsize=13, fontweight='bold')
    plt.title(f'Inference Speed Comparison ({qubit_label}-qubit)',
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=12, frameon=True)
    plt.grid(True, linestyle='--', alpha=0.4, which='both')
    plt.tight_layout()
    
    plot_path = f"{OUTPUT_DIR}/a_q1_inference_speed.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" Plot saved: {plot_path}")
    
    print(f"\n KEY FINDING:")
    avg_speedup = np.mean([r['speedup'] for r in results])
    print(f"   Average speedup: {avg_speedup:.0f}× faster than Qiskit!")


def main():
    benchmark(str(TARGET_QUBIT))


if __name__ == '__main__':
    main()