
import numpy as np

MAX_QUBITS = 6
NODE_DIM = 2 + MAX_QUBITS   # 8


def build_qig(circuit, max_qubits=MAX_QUBITS):
    u3 = np.zeros(max_qubits, dtype=np.float32)
    czdeg = np.zeros(max_qubits, dtype=np.float32)
    A = np.zeros((max_qubits, max_qubits), dtype=np.float32)
    for g in circuit:
        t = int(g[0])
        if t == 1:                                  # U3 on qubit g[1]
            q = int(g[1])
            if 0 <= q < max_qubits:
                u3[q] += 1.0
        elif t == 2:                                # CZ bond (g[1], g[2])
            a, b = int(g[1]), int(g[2])
            if 0 <= a < max_qubits and 0 <= b < max_qubits and a != b:
                A[a, b] += 1.0; A[b, a] += 1.0
                czdeg[a] += 1.0; czdeg[b] += 1.0
    onehot = np.eye(max_qubits, dtype=np.float32)
    X = np.concatenate([u3[:, None], czdeg[:, None], onehot], axis=1)  # [6, 8]
    return X, A


def encode_circuits(circuits, max_qubits=MAX_QUBITS):
    nodes, adjs = [], []
    for c in circuits:
        X, A = build_qig(c, max_qubits)
        nodes.append(X); adjs.append(A)
    return nodes, adjs


if __name__ == '__main__':
    # batch-encode from list_circuit.pkl in every dataset folder (run once on the server)
    import os, pickle, argparse
    p = argparse.ArgumentParser()
    p.add_argument("--base_dir", default="GeneratedCircuits")
    p.add_argument("--qubits", nargs="+", default=["4", "5", "6", "Mix"])
    a = p.parse_args()
    for q in a.qubits:
        for sub in ["Graph_Entanglement", "Graph_Scott2"]:
            folder = f"{a.base_dir}/qubit-{q}/{sub}"
            cpath = os.path.join(folder, "list_circuit.pkl")
            if not os.path.exists(cpath):
                print(f"  skip (no circuits): {cpath}"); continue
            with open(cpath, "rb") as f:
                circuits = pickle.load(f)
            nodes, adjs = encode_circuits(circuits)
            with open(os.path.join(folder, "list_qig_nodes.pkl"), "wb") as f:
                pickle.dump(nodes, f)
            with open(os.path.join(folder, "list_qig_adj.pkl"), "wb") as f:
                pickle.dump(adjs, f)
            print(f"  QIG encoded {len(circuits)} circuits -> {folder}/list_qig_{{nodes,adj}}.pkl")