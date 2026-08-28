import os
import pickle
import numpy as np
import qiskit
from qiskit import QuantumCircuit
from qiskit.quantum_info import partial_trace, Statevector
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import warnings


warnings.filterwarnings('ignore')

# CONFIG 
NUM_SAMPLES = 5000  

NUM_CORES = max(1, cpu_count() - 2) 

def get_meyer_wallach_measure(state_vector, num_qubits):
    """Menghitung metrik Entanglement Meyer-Wallach (Q)"""
    entropy_sum = 0
    for k in range(num_qubits):
        try:
            # Trace out semua qubit kecuali qubit ke-k
            rho_k = partial_trace(state_vector, [i for i in range(num_qubits) if i != k])
            # Hitung kemurnian (purity)
            purity = np.real(np.trace(rho_k.data @ rho_k.data))
            entropy_sum += purity
        except:
            pass
    Q = 2 * (1 - (entropy_sum / num_qubits))
    return Q

def process_single_circuit(args):
    """Fungsi Pekerja (Worker) untuk 1 sirkuit"""
    circuit_ops, num_qubits, num_samples = args
    mw_sum = 0
    valid_samples = 0
    
    for _ in range(num_samples):
        qc = QuantumCircuit(num_qubits)
        
        # Membangun sirkuit dari object mentah (dari list_cir)
        for gate in circuit_ops:
            try:
                # Jika 1 qubit (U3 Gate)
                if gate.qubits == 1:
                    target_qubit = gate.act_on[0]
                    theta = np.random.uniform(0, 2 * np.pi)
                    phi = np.random.uniform(0, 2 * np.pi)
                    lam = np.random.uniform(0, 2 * np.pi)
                    qc.u(theta, phi, lam, target_qubit)
                # Jika 2 qubit (CZ Gate)
                elif gate.qubits == 2:
                    control_qubit = gate.act_on[0]
                    target_qubit = gate.act_on[1]
                    qc.cz(control_qubit, target_qubit)
            except Exception:
                continue 

        # Simulasi & Kalkulasi MW
        try:
            state = Statevector.from_instruction(qc)
            Q_val = get_meyer_wallach_measure(state, num_qubits)
            mw_sum += Q_val
            valid_samples += 1
        except Exception:
            pass 
            
    if valid_samples > 0:
        return mw_sum / valid_samples
    else:
        return 0.0

def main():
    print(f" SERVER MODE: Menggunakan {NUM_CORES} CPU Cores")
    print(" Memulai Generasi Ground Truth Entanglement (Meyer-Wallach)...\n")
    
    BASE_DIR = "GeneratedCircuits"
    
    # Sesuai dengan distribusi dataset di list2graph.py Anda
    task_config = {
        4: range(10, 30), # Qubit 4: Gate 10 sampai 29
        5: range(15, 35), # Qubit 5: Gate 15 sampai 34
        6: range(20, 40)  # Qubit 6: Gate 20 sampai 39
    }

    for qubit, gate_range in task_config.items():
        print(f"{'='*50}\n Memproses Qubit: {qubit}\n{'='*50}")
        
        load_dir = os.path.join(BASE_DIR, f"qubit-{qubit}", "list_cir")
        save_dir = os.path.join(BASE_DIR, f"qubit-{qubit}", "Entanglement")
        os.makedirs(save_dir, exist_ok=True) # Buat folder jika belum ada
        
        for gate_num in gate_range:
            file_path = os.path.join(load_dir, f"gate-number-{gate_num}.pkl")
            save_path = os.path.join(save_dir, f"gate-number-{gate_num}.pkl")
            
            # Lewati jika sudah pernah dihitung (bisa di-resume jika terputus)
            if os.path.exists(save_path):
                print(f" Lewati Gate {gate_num}: File sudah ada.")
                continue
                
            if not os.path.exists(file_path):
                print(f" File tidak ditemukan: {file_path}")
                continue

            # Load 500 sirkuit
            with open(file_path, 'rb') as f:
                circuits = pickle.load(f)
            
            print(f" Menghitung Entanglement untuk Gate {gate_num} ({len(circuits)} sirkuit)...")
            
            # Siapkan tugas untuk multiprocessing
            tasks = [(ops, qubit, NUM_SAMPLES) for ops in circuits]
            results = []
            
            # Eksekusi Multiprocessing
            with Pool(processes=NUM_CORES) as pool:
                # Menggunakan tqdm untuk progress bar per file
                for res in tqdm(pool.imap(process_single_circuit, tasks), total=len(tasks), leave=False):
                    results.append(res)
            
            # Simpan hasil
            with open(save_path, 'wb') as f:
                pickle.dump(results, f)

    print("\n  Data berhasil disimpan di folder 'Entanglement'.")

if __name__ == "__main__":
    main()