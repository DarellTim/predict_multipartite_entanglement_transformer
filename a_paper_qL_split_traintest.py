
import os
import pickle
import numpy as np
import argparse

BASE_DIR = "GeneratedCircuits"
METRIC = 'qL'  # untuk L-entropy
GRAPH_FOLDER = 'Graph_Scott2'  # reuse struktur graph yang sama
LABEL_FILE = 'list_lentropy.pkl'
SEED = 42
TEST_RATIO = 0.2

# Mix: stratified 1:1:1 across 4,5,6-qubit
QUBITS_FOR_MIX = ['4', '5', '6']


def split_one_qubit(qubit_label):
    folder = os.path.join(BASE_DIR, f"qubit-{qubit_label}", GRAPH_FOLDER)
    label_path = os.path.join(folder, LABEL_FILE)
    if not os.path.exists(label_path):
        print(f" {label_path} tidak ditemukan. Jalankan paper_lentropy_calc.py + paper_scott_graph_2.py dulu.")
        return False

    with open(label_path, 'rb') as f:
        labels_raw = pickle.load(f)
    N = len(labels_raw)

    rng = np.random.default_rng(SEED)
    all_idx = np.arange(N)
    rng.shuffle(all_idx)
    n_test = int(round(TEST_RATIO * N))
    test_idx = sorted(all_idx[:n_test].tolist())
    train_idx = sorted(all_idx[n_test:].tolist())

    qubit_dir = os.path.join(BASE_DIR, f"qubit-{qubit_label}")
    train_path = os.path.join(qubit_dir, f"a_train_indices_{METRIC}.pkl")
    test_path = os.path.join(qubit_dir, f"a_test_indices_{METRIC}.pkl")
    with open(train_path, 'wb') as f:
        pickle.dump(train_idx, f)
    with open(test_path, 'wb') as f:
        pickle.dump(test_idx, f)
    print(f" Qubit-{qubit_label}: N={N}, train={len(train_idx)}, test={len(test_idx)}")
    return True


def split_mix():
    """Stratified split for Mix dataset: 80:20 per qubit count, then merge."""
    folder = os.path.join(BASE_DIR, f"qubit-Mix", GRAPH_FOLDER)
    label_path = os.path.join(folder, LABEL_FILE)
    if not os.path.exists(label_path):
        print(f" {label_path} tidak ditemukan.")
        return False

    with open(label_path, 'rb') as f:
        labels_raw = pickle.load(f)
    N = len(labels_raw)
    # Assume Mix dataset is concatenation of qubit-4, qubit-5, qubit-6 in order,
    # each with equal size N/3. Verify and split per-stratum.
    per_stratum = N // 3
    if per_stratum * 3 != N:
        print(f"  WARNING: Mix dataset size {N} bukan kelipatan 3. Pakai split tunggal.")
        return split_one_qubit('Mix')

    rng = np.random.default_rng(SEED)
    train_all = []
    test_all = []
    for s in range(3):
        start = s * per_stratum
        idx = np.arange(start, start + per_stratum)
        rng.shuffle(idx)
        n_test = int(round(TEST_RATIO * per_stratum))
        test_all.extend(idx[:n_test].tolist())
        train_all.extend(idx[n_test:].tolist())
    train_all = sorted(train_all)
    test_all = sorted(test_all)

    qubit_dir = os.path.join(BASE_DIR, f"qubit-Mix")
    with open(os.path.join(qubit_dir, f"a_train_indices_{METRIC}.pkl"), 'wb') as f:
        pickle.dump(train_all, f)
    with open(os.path.join(qubit_dir, f"a_test_indices_{METRIC}.pkl"), 'wb') as f:
        pickle.dump(test_all, f)
    print(f" Qubit-Mix (stratified): N={N}, train={len(train_all)}, test={len(test_all)}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qubit", type=str, default="all",
                        help="4, 5, 6, Mix, or all")
    args = parser.parse_args()

    if args.qubit == "all":
        for q in ['4', '5', '6']:
            split_one_qubit(q)
        split_mix()
    elif args.qubit == 'Mix':
        split_mix()
    else:
        split_one_qubit(args.qubit)


if __name__ == "__main__":
    main()