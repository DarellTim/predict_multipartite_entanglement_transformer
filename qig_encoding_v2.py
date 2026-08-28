
import numpy as np


def infer_nqubits(circuits):
    m = 0
    for c in circuits:
        for g in c:
            m = max(m, int(g[1]), int(g[2]) if int(g[0]) == 2 else 0)
    return m + 1


def build_qig(circuit, n_qubits):
    u3 = np.zeros(n_qubits, dtype=np.float32)
    czdeg = np.zeros(n_qubits, dtype=np.float32)
    A = np.zeros((n_qubits, n_qubits), dtype=np.float32)
    for g in circuit:
        t = int(g[0])
        if t == 1:
            q = int(g[1])
            if 0 <= q < n_qubits:
                u3[q] += 1.0
        elif t == 2:
            a, b = int(g[1]), int(g[2])
            if 0 <= a < n_qubits and 0 <= b < n_qubits and a != b:
                A[a, b] += 1.0; A[b, a] += 1.0
                czdeg[a] += 1.0; czdeg[b] += 1.0
    onehot = np.eye(n_qubits, dtype=np.float32)
    return np.concatenate([u3[:, None], czdeg[:, None], onehot], axis=1), A


def encode_circuits(circuits, n_qubits=None):
    if n_qubits is None:
        n_qubits = infer_nqubits(circuits)
    nodes, adjs = [], []
    for c in circuits:
        X, A = build_qig(c, n_qubits)
        nodes.append(X); adjs.append(A)
    return nodes, adjs, n_qubits


if __name__ == '__main__':
    import os, pickle, argparse
    p = argparse.ArgumentParser()
    p.add_argument("--base_dir", default="GeneratedCircuits")
    p.add_argument("--qubits", nargs="+", default=["7", "8"])
    p.add_argument("--max_qubits", type=int, default=0, help="0 = infer per folder")
    a = p.parse_args()
    for q in a.qubits:
        for sub in ["Graph_Entanglement", "Graph_Scott2"]:
            folder = f"{a.base_dir}/qubit-{q}/{sub}"
            cpath = os.path.join(folder, "list_circuit.pkl")
            if not os.path.exists(cpath):
                print(f"  skip (no circuits): {cpath}"); continue
            circuits = pickle.load(open(cpath, "rb"))
            nq = a.max_qubits if a.max_qubits > 0 else infer_nqubits(circuits)
            nodes, adjs, nq = encode_circuits(circuits, nq)
            pickle.dump(nodes, open(os.path.join(folder, "list_qig_nodes.pkl"), "wb"))
            pickle.dump(adjs, open(os.path.join(folder, "list_qig_adj.pkl"), "wb"))
            print(f"  qubit-{q}/{sub}: {len(circuits)} circuits, n_qubits={nq} "
                  f"-> QIG nodes {nodes[0].shape}, adj {adjs[0].shape}")