import os
import pickle
import numpy as np
import itertools
from qiskit import QuantumCircuit
from qiskit.quantum_info import partial_trace, Statevector
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

NUM_SAMPLES = 5000  
NUM_CORES = max(1, cpu_count() - 2) 

def get_scott_measure_order_2(state_vector, num_qubits):
    """Menghitung metrik Entanglement Scott Orde-2 (Q_2)"""
    m = 2
    if num_qubits <= m:
        return 0.0 # Tidak bisa dihitung jika jumlah qubit <= 2
        
    entropy_sum = 0
    all_qubits = set(range(num_qubits))
    
    # Dapatkan semua kombinasi pasangan qubit
    combinations = list(itertools.combinations(range(num_qubits), m))
    
    for S in combinations:
        try:
            # Trace out semua qubit kecuali yang ada di pasangan S
            trace_out_indices = list(all_qubits - set(S))
            rho_S = partial_trace(state_vector, trace_out_indices)
            
            purity = np.real(np.trace(rho_S.data @ rho_S.data))
            entropy_sum += purity
        except:
            pass
            
    # Rata-rata kemurnian dari semua pasangan
    avg_purity = entropy_sum / len(combinations)
    
    # Hitung Q_2 sesuai rumus Scott
    D = 2 # Dimensi untuk qubit
    pref = (D**m) / ((D**m) - 1) # Untuk m=2, pref = 4/3
    Q_2 = pref * (1 - avg_purity)
    
    return Q_2

def process_single_circuit(args):
    """Fungsi Pekerja untuk 1 sirkuit (KHUSUS SCOTT-2)"""
    circuit_ops, num_qubits, num_samples = args
    scott_sum = 0.0
    valid_samples = 0
    
    for _ in range(num_samples):
        qc = QuantumCircuit(num_qubits)
        
        for gate in circuit_ops:
            try:
                if gate.qubits == 1:
                    target_qubit = gate.act_on[0]
                    theta, phi, lam = np.random.uniform(0, 2 * np.pi, 3)
                    qc.u(theta, phi, lam, target_qubit)
                elif gate.qubits == 2:
                    control_qubit = gate.act_on[0]
                    target_qubit = gate.act_on[1]
                    qc.cz(control_qubit, target_qubit)
            except Exception:
                continue 

        try:
            state = Statevector.from_instruction(qc)
            Q_val = get_scott_measure_order_2(state, num_qubits)
            scott_sum += Q_val
            valid_samples += 1
        except Exception:
            pass 
            
    if valid_samples > 0:
        return scott_sum / valid_samples
    else:
        return 0.0

def main():
    print(f" SERVER MODE: Menggunakan {NUM_CORES} CPU Cores")
    print(" Memulai Generasi Ground Truth Entanglement (KHUSUS SCOTT ORDE-2)...\n")
    
    BASE_DIR = "GeneratedCircuits"
    task_config = {
        4: range(10, 30),
        5: range(15, 35),
        6: range(20, 40)
    }

    for qubit, gate_range in task_config.items():
        print(f"{'='*50}\n🔍 Memproses Qubit: {qubit}\n{'='*50}")
        
        load_dir = os.path.join(BASE_DIR, f"qubit-{qubit}", "list_cir")
        # Folder BARU khusus Scott
        save_dir = os.path.join(BASE_DIR, f"qubit-{qubit}", "Entanglement_Scott2")
        os.makedirs(save_dir, exist_ok=True)
        
        for gate_num in gate_range:
            file_path = os.path.join(load_dir, f"gate-number-{gate_num}.pkl")
            save_path = os.path.join(save_dir, f"gate-number-{gate_num}.pkl")
            
            if os.path.exists(save_path):
                print(f" Lewati Gate {gate_num}: File sudah ada.")
                continue
                
            if not os.path.exists(file_path):
                continue

            with open(file_path, 'rb') as f:
                circuits = pickle.load(f)
            
            print(f" Menghitung Scott-2 untuk Gate {gate_num} ({len(circuits)} sirkuit)...")
            
            tasks = [(ops, qubit, NUM_SAMPLES) for ops in circuits]
            results = []
            
            with Pool(processes=NUM_CORES) as pool:
                for res in tqdm(pool.imap(process_single_circuit, tasks), total=len(tasks), leave=False):
                    results.append(res)
            
            with open(save_path, 'wb') as f:
                pickle.dump(results, f)

    print("\n finished.")

if __name__ == "__main__":
    main()