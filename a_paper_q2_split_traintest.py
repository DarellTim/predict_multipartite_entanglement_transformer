
import os
import pickle
import numpy as np

SPLIT_SEED = 42
TRAIN_RATIO = 0.8
BASE_DIR = "GeneratedCircuits"

QUBITS_TO_SPLIT = ["4", "5", "6", "Mix"]


def stratified_split_per_qubit(qubits_in_mix, total_per_qubit=10000):
    train_indices_global = []
    test_indices_global = []
    rng = np.random.default_rng(SPLIT_SEED)
    
    for q_idx, qubit in enumerate(qubits_in_mix):
        start_idx = q_idx * total_per_qubit
        end_idx = (q_idx + 1) * total_per_qubit
        local_indices = np.arange(start_idx, end_idx)
        rng.shuffle(local_indices)
        n_train = int(np.floor(TRAIN_RATIO * total_per_qubit))
        train_indices_global.extend(local_indices[:n_train].tolist())
        test_indices_global.extend(local_indices[n_train:].tolist())
    
    return np.array(train_indices_global), np.array(test_indices_global)


def simple_split(total_len):
    rng = np.random.default_rng(SPLIT_SEED)
    indices = np.arange(total_len)
    rng.shuffle(indices)
    n_train = int(np.floor(TRAIN_RATIO * total_len))
    return indices[:n_train], indices[n_train:]


def process_qubit(qubit_label):
    print(f"\n{'='*60}")
    print(f"⚙️ Splitting Scott-2 Qubit-{qubit_label}")
    print(f"{'='*60}")
    
    folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Scott2"
    if not os.path.exists(folder):
        print(f"    {folder} tidak ada, skip")
        return
    
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    total_len = len(graphs)
    print(f"   Total circuits: {total_len}")
    
    if qubit_label == "Mix":
        train_idx, test_idx = stratified_split_per_qubit(["4", "5", "6"])
        print(f"   Stratified split per qubit count")
    else:
        train_idx, test_idx = simple_split(total_len)
        print(f" Random 80:20 split")
    
    print(f"   Train: {len(train_idx)}, Test: {len(test_idx)}")
    overlap = len(set(train_idx.tolist()) & set(test_idx.tolist()))
    assert overlap == 0
    print(f"  No train-test overlap")
    
    save_dir = f"{BASE_DIR}/qubit-{qubit_label}"
    with open(os.path.join(save_dir, "a_train_indices_q2.pkl"), 'wb') as f:
        pickle.dump(train_idx, f)
    with open(os.path.join(save_dir, "a_test_indices_q2.pkl"), 'wb') as f:
        pickle.dump(test_idx, f)
    print(f"   Saved indices")


def main():
    print(" Stratified Split Scott-2 (audit-aligned)")
    print(f"   Seed: {SPLIT_SEED}, Train ratio: {TRAIN_RATIO}")
    
    for q in QUBITS_TO_SPLIT:
        process_qubit(q)
    
    print("\n FINISHED")


if __name__ == '__main__':
    main()