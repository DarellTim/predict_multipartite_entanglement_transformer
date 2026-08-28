
import os
import sys
import pickle
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q78_config import BASE_DIR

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
    parser.add_argument('--qubits', type=int, nargs='+', default=[4, 5, 6, 7, 8])
    parser.add_argument('--metrics', type=str, nargs='+', default=['q1', 'q2'],
                        choices=['q1', 'q2'])
    args = parser.parse_args()

    print(f"=== UNIFIKASI: Bangun Mix dari qubit {args.qubits} ===\n")

    for metric in args.metrics:
        gf = GRAPH_FOLDER[metric]
        lf = LABEL_FILE[metric]
        all_circ, all_lbl, all_graph, all_adj = [], [], [], []
        per_q_counts = []
        ok = True
        for q in args.qubits:
            folder = os.path.join(BASE_DIR, f'qubit-{q}', gf)
            try:
                circ = load_pkl(os.path.join(folder, 'list_circuit.pkl'))
                lbl = load_pkl(os.path.join(folder, lf))
                graph = load_pkl(os.path.join(folder, 'list_graph.pkl'))
                adj = load_pkl(os.path.join(folder, 'list_adj.pkl'))
            except FileNotFoundError as e:
                print(f"  [MISS] qubit-{q} {metric.upper()}: {e} -> Mix {metric} dilewati")
                ok = False
                break
            all_circ.extend(circ)
            all_lbl.extend(lbl)
            all_graph.extend(graph)
            all_adj.extend(adj)
            per_q_counts.append((q, len(circ)))
        if not ok:
            continue

        save_dir = os.path.join(BASE_DIR, 'qubit-Mix', gf)
        os.makedirs(save_dir, exist_ok=True)
        save_pkl(all_circ, os.path.join(save_dir, 'list_circuit.pkl'))
        save_pkl(all_lbl, os.path.join(save_dir, lf))
        save_pkl(all_graph, os.path.join(save_dir, 'list_graph.pkl'))
        save_pkl(all_adj, os.path.join(save_dir, 'list_adj.pkl'))
        breakdown = ', '.join(f'q{q}={n}' for q, n in per_q_counts)
        print(f"  [ok] Mix {metric.upper()}: total {len(all_circ)} ({breakdown}) -> {save_dir}")

    print("\n    SELESAI build Mix. Lanjut: q78_unify_split.py")


if __name__ == '__main__':
    main()