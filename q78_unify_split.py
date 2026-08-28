
import os
import sys
import pickle
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q78_config import BASE_DIR, SPLIT_SEED, TRAIN_RATIO

GRAPH_FOLDER = {'q1': 'Graph_Entanglement', 'q2': 'Graph_Scott2'}


def simple_split(total_len):
    rng = np.random.default_rng(SPLIT_SEED)
    indices = np.arange(total_len)
    rng.shuffle(indices)
    n_train = int(np.floor(TRAIN_RATIO * total_len))
    return indices[:n_train], indices[n_train:]


def stratified_split_per_qubit(qubits_to_split, total_per_qubit=10000):
    train_g, test_g = [], []
    rng = np.random.default_rng(SPLIT_SEED)
    for q_idx, _qubit in enumerate(qubits_to_split):
        start, end = q_idx * total_per_qubit, (q_idx + 1) * total_per_qubit
        local = np.arange(start, end)
        rng.shuffle(local)
        n_train = int(np.floor(TRAIN_RATIO * total_per_qubit))
        train_g.extend(local[:n_train].tolist())
        test_g.extend(local[n_train:].tolist())
    return np.array(train_g), np.array(test_g)


def write_indices(qubit_label, metric, train_idx, test_idx):
    out_dir = os.path.join(BASE_DIR, f'qubit-{qubit_label}')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f'a_train_indices_{metric}.pkl'), 'wb') as f:
        pickle.dump(train_idx, f)
    with open(os.path.join(out_dir, f'a_test_indices_{metric}.pkl'), 'wb') as f:
        pickle.dump(test_idx, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qubits', type=int, nargs='+', default=[4, 5, 6, 7, 8])
    parser.add_argument('--metrics', type=str, nargs='+', default=['q1', 'q2'],
                        choices=['q1', 'q2'])
    parser.add_argument('--total_per_qubit', type=int, default=10000)
    args = parser.parse_args()

    print(f"=== UNIFIKASI: Split {args.qubits} + Mix (seed={SPLIT_SEED}) ===\n")

    for metric in args.metrics:
        gf = GRAPH_FOLDER[metric]
        # Per-qubit simple split
        for q in args.qubits:
            folder = os.path.join(BASE_DIR, f'qubit-{q}', gf)
            gp = os.path.join(folder, 'list_graph.pkl')
            if not os.path.exists(gp):
                print(f"  [MISS] qubit-{q} {metric.upper()} (lewati)")
                continue
            with open(gp, 'rb') as f:
                total = len(pickle.load(f))
            tr, te = simple_split(total)
            assert len(set(tr.tolist()) & set(te.tolist())) == 0
            write_indices(str(q), metric, tr, te)
            print(f"  [ok] qubit-{q} {metric.upper()}: total={total} train={len(tr)} test={len(te)}")

        # Mix stratified split (urutan qubit harus sama dengan build_mix)
        mix_folder = os.path.join(BASE_DIR, 'qubit-Mix', gf)
        mix_gp = os.path.join(mix_folder, 'list_graph.pkl')
        if os.path.exists(mix_gp):
            with open(mix_gp, 'rb') as f:
                mix_total = len(pickle.load(f))
            expected = len(args.qubits) * args.total_per_qubit
            if mix_total != expected:
                print(f"  [warn] Mix total={mix_total} != {expected} "
                      f"(asumsi {args.total_per_qubit}/qubit). Stratifikasi tetap pakai blok ini.")
            tr, te = stratified_split_per_qubit(args.qubits, args.total_per_qubit)
            assert len(set(tr.tolist()) & set(te.tolist())) == 0
            write_indices('Mix', metric, tr, te)
            print(f"  [ok] qubit-Mix {metric.upper()}: total={mix_total} "
                  f"train={len(tr)} test={len(te)} (stratified {args.qubits})")
        else:
            print(f"  [skip] Mix {metric.upper()} belum dibangun (jalankan q78_unify_build_mix.py)")
        print()

    print("    SELESAI split. Lanjut training: q78_step4_train.py --qubit {4,5,6,7,8,Mix}")


if __name__ == '__main__':
    main()