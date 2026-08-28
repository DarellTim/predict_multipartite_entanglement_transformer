

import os
import pickle
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# ============================================================
# CONFIG
# ============================================================
NUM_SAMPLES = 5000
NUM_CORES = max(1, cpu_count() - 2)

PARTITION = {
    4: ([0, 1], [2], [3]),
    5: ([0, 1], [2], [3, 4]),
    6: ([0, 1], [2, 3], [4, 5]),
}

LOG2 = np.log(2.0)
BASE_DIR = "GeneratedCircuits"
GRAPH_FOLDER = "Graph_Scott2"


# ============================================================
# CORE: L-entropy computation
# ============================================================
def von_neumann_entropy(rho, eps=1e-12):
    """von Neumann entropy in natural-log units."""
    eigs = np.linalg.eigvalsh(rho)
    eigs = eigs[eigs > eps]
    return float(-np.sum(eigs * np.log(eigs)))


def partial_trace_pure(psi, dims, keep):
    """Partial trace of |psi><psi| keeping subsystems in `keep` (sorted)."""
    n = len(dims)
    psi_t = psi.reshape(dims)
    trace_out = [i for i in range(n) if i not in keep]
    perm = list(keep) + trace_out
    psi_t = np.transpose(psi_t, perm)
    keep_dim = int(np.prod([dims[i] for i in keep]))
    trace_dim = int(np.prod([dims[i] for i in trace_out])) if trace_out else 1
    psi_mat = psi_t.reshape(keep_dim, trace_dim)
    return psi_mat @ psi_mat.conj().T


def reflected_entropy(rho_AB, dim_A, dim_B, eps=1e-12):
    """Reflected entropy S_R(A:B) via canonical purification."""
    eigs, vecs = np.linalg.eigh(rho_AB)
    mask = eigs > eps
    eigs = eigs[mask]
    vecs = vecs[:, mask]
    sqrt_eigs = np.sqrt(eigs)

    V = vecs.reshape(dim_A, dim_B, -1)
    psi = np.einsum('abk,cdk,k->abcd', V, V.conj(), sqrt_eigs)
    psi = np.transpose(psi, (0, 2, 1, 3))
    M = psi.reshape(dim_A * dim_A, dim_B * dim_B)
    rho_AA = M @ M.conj().T
    return von_neumann_entropy(rho_AA, eps)


def bipartite_lentropy(psi, dims, A_idx, B_idx, eps=1e-12):
    """l_{A,B} = min{2 S(A), 2 S(B)} - S_R(A:B)"""
    AB_idx = sorted(A_idx + B_idx)
    rho_AB = partial_trace_pure(psi, dims, AB_idx)

    nA, nB = len(A_idx), len(B_idx)
    nAB = nA + nB
    dim_per_sub = [dims[i] for i in AB_idx]
    rho_tensor = rho_AB.reshape(dim_per_sub + dim_per_sub)
    pos_A = [AB_idx.index(a) for a in A_idx]
    pos_B = [AB_idx.index(b) for b in B_idx]
    new_order_ket = pos_A + pos_B
    new_order_bra = [p + nAB for p in new_order_ket]
    rho_tensor = np.transpose(rho_tensor, new_order_ket + new_order_bra)

    dim_A = int(np.prod([dims[i] for i in A_idx]))
    dim_B = int(np.prod([dims[i] for i in B_idx]))
    rho_AB_reordered = rho_tensor.reshape(dim_A * dim_B, dim_A * dim_B)

    rho_A = partial_trace_pure(psi, dims, A_idx)
    rho_B = partial_trace_pure(psi, dims, B_idx)
    S_A = von_neumann_entropy(rho_A, eps)
    S_B = von_neumann_entropy(rho_B, eps)

    S_R = reflected_entropy(rho_AB_reordered, dim_A, dim_B, eps)
    return min(2 * S_A, 2 * S_B) - S_R


def get_lentropy_measure(state_vector, num_qubits):
    """Tripartite L-entropy in log_2 units (GHZ_3 = 1.0)."""
    if num_qubits not in PARTITION:
        return 0.0
    A, B, C = PARTITION[num_qubits]
    dims = [2] * num_qubits
    psi = np.asarray(state_vector.data, dtype=complex).ravel()

    try:
        l_AB = bipartite_lentropy(psi, dims, A, B)
        l_AC = bipartite_lentropy(psi, dims, A, C)
        l_BC = bipartite_lentropy(psi, dims, B, C)
    except Exception:
        return 0.0

    l_AB = max(l_AB, 0.0)
    l_AC = max(l_AC, 0.0)
    l_BC = max(l_BC, 0.0)
    l_ABC_nat = (l_AB * l_AC * l_BC) ** (1.0 / 3.0)
    return float(l_ABC_nat / LOG2)


# ============================================================
# Worker (one circuit: average L-entropy over NUM_SAMPLES random theta)
# ============================================================
def process_single_circuit(args):
    circuit_ops, num_qubits, num_samples = args
    l_sum = 0.0
    valid_samples = 0

    for _ in range(num_samples):
        qc = QuantumCircuit(num_qubits)
        for gate in circuit_ops:
            try:
                # gate = [gate_type, q_a, q_b]
                gate_type = gate[0]
                if gate_type == 1:
                    # 1-qubit U3
                    target = gate[1]
                    theta, phi, lam = np.random.uniform(0, 2 * np.pi, 3)
                    qc.u(theta, phi, lam, target)
                elif gate_type == 2:
                    # 2-qubit CZ
                    ctrl = gate[1]
                    targ = gate[2]
                    qc.cz(ctrl, targ)
            except Exception:
                continue
        try:
            state = Statevector.from_instruction(qc)
            l_val = get_lentropy_measure(state, num_qubits)
            l_sum += l_val
            valid_samples += 1
        except Exception:
            pass

    if valid_samples > 0:
        return l_sum / valid_samples
    return 0.0


# ============================================================
# Per-qubit driver
# ============================================================
def process_qubit(qubit_label):
    """Hitung L-entropy untuk semua circuit di Graph_Scott2/list_circuit.pkl."""
    print(f"\n{'='*60}")
    print(f" Memproses Qubit: {qubit_label}")
    print(f"{'='*60}")

    folder = os.path.join(BASE_DIR, f"qubit-{qubit_label}", GRAPH_FOLDER)
    circuit_path = os.path.join(folder, 'list_circuit.pkl')
    scott2_path = os.path.join(folder, 'list_scott2.pkl')
    out_path = os.path.join(folder, 'list_lentropy.pkl')

    if not os.path.exists(circuit_path):
        print(f"  {circuit_path} tidak ditemukan, skip.")
        return False

    if os.path.exists(out_path):
        print(f"  {out_path} sudah ada, skip. Hapus file ini kalau mau recompute.")
        return True

    with open(circuit_path, 'rb') as f:
        circuits = pickle.load(f)
    print(f"  Loaded {len(circuits)} circuits")

    # Ambil num_qubits dan num_gates per circuit dari list_scott2.pkl
    # (format: ndarray [num_qubits, num_gates, scott2_value])
    # Ini untuk Mix dataset, di mana tiap circuit punya num_qubits berbeda.
    if not os.path.exists(scott2_path):
        print(f"  {scott2_path} tidak ditemukan, skip.")
        return False
    with open(scott2_path, 'rb') as f:
        scott2_data = pickle.load(f)
    if len(scott2_data) != len(circuits):
        print(f"  MISMATCH: circuits={len(circuits)}, scott2={len(scott2_data)}")
        return False

    nq_per_circuit = [int(item[0]) for item in scott2_data]
    ng_per_circuit = [int(item[1]) for item in scott2_data]

    # Quick sanity check: bandingkan dengan jumlah gates di list_circuit
    actual_ng = [len(c) for c in circuits]
    mismatches = sum(1 for a, b in zip(actual_ng, ng_per_circuit) if a != b)
    if mismatches > 0:
        print(f"  WARNING: {mismatches} circuits have ng mismatch between list_circuit and list_scott2")
        print(f"  Using num_gates from list_circuit (actual)")
        ng_per_circuit = actual_ng

    # Build tasks
    tasks = [(circuits[i], nq_per_circuit[i], NUM_SAMPLES) for i in range(len(circuits))]

    print(f"  Computing L-entropy with {NUM_CORES} cores, {NUM_SAMPLES} samples/circuit...")
    results = []
    with Pool(processes=NUM_CORES) as pool:
        for res in tqdm(pool.imap(process_single_circuit, tasks),
                        total=len(tasks), leave=True):
            results.append(res)

    # Build output in same format as list_scott2.pkl: ndarray [nq, ng, qL]
    out_data = []
    for i, qL in enumerate(results):
        out_data.append(np.array([nq_per_circuit[i], ng_per_circuit[i], qL], dtype=np.float64))

    with open(out_path, 'wb') as f:
        pickle.dump(out_data, f)
    print(f"  Saved {out_path}")
    print(f"  qL range: [{min(results):.4f}, {max(results):.4f}], mean={np.mean(results):.4f}")
    return True


def main():
    print(f" SERVER MODE: Menggunakan {NUM_CORES} CPU Cores")
    print(" Memulai Generasi Ground Truth Entanglement (L-ENTROPY)...\n")
    print(f" Partition scheme (tripartite kontigu):")
    for q, p in PARTITION.items():
        print(f"   {q}-qubit: A={p[0]}, B={p[1]}, C={p[2]}")

    # Per-qubit: 4, 5, 6
    for qubit in ['4', '5', '6']:
        process_qubit(qubit)

    # Mix dataset
    process_qubit('Mix')

    print("\n selesai.")


if __name__ == "__main__":
    main()