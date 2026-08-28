
import os
import sys
import pickle
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q78_step2_encode_dag import list_to_adj   # logika encoding identik dengan repo asli
from q78_config import BASE_DIR, MAX_QUBITS, MAX_GATENUM, FEATURE_DIM, NUM_NODES

GRAPH_FOLDER = {'q1': 'Graph_Entanglement', 'q2': 'Graph_Scott2'}
LABEL_FILE = {'q1': 'list_ent.pkl', 'q2': 'list_scott2.pkl'}


def load_pkl(p):
    with open(p, 'rb') as f:
        return pickle.load(f)


def save_pkl(d, p):
    with open(p, 'wb') as f:
        pickle.dump(d, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qubits', type=int, nargs='+', default=[4, 5, 6])
    parser.add_argument('--metrics', type=str, nargs='+', default=['q1', 'q2'],
                        choices=['q1', 'q2'])
    args = parser.parse_args()

    print(f"=== UNIFIKASI: Re-encode {args.qubits} ke ({MAX_QUBITS},{MAX_GATENUM}) "
          f"-> fitur {FEATURE_DIM}, node {NUM_NODES} ===")
    print("    (ground-truth TIDAK dihitung ulang; hanya graph/adj yang diperbarui)\n")

    for q in args.qubits:
        for metric in args.metrics:
            folder = os.path.join(BASE_DIR, f'qubit-{q}', GRAPH_FOLDER[metric])
            circ_path = os.path.join(folder, 'list_circuit.pkl')
            if not os.path.exists(circ_path):
                print(f"  [MISS] {circ_path} (lewati)")
                continue
            circuits = load_pkl(circ_path)
            # encode ulang pada dimensi global baru (default config = 8,49)
            res_graph, res_adj = list_to_adj(circuits)  # pakai MAX_QUBITS/MAX_GATENUM dari config
            save_pkl(res_graph, os.path.join(folder, 'list_graph.pkl'))
            save_pkl(res_adj, os.path.join(folder, 'list_adj.pkl'))
            g0 = np.asarray(res_graph[0])
            a0 = np.asarray(res_adj[0])
            assert g0.shape == (NUM_NODES, FEATURE_DIM), f"dim fitur salah: {g0.shape}"
            assert a0.shape == (NUM_NODES, NUM_NODES), f"dim adj salah: {a0.shape}"
            print(f"  [ok] qubit-{q} {metric.upper()}: {len(circuits)} sirkuit "
                  f"-> graph {g0.shape}, adj {a0.shape}")
    print("\n    SELESAI re-encode. Lanjut: q78_unify_build_mix.py lalu q78_unify_split.py")


if __name__ == '__main__':
    main()