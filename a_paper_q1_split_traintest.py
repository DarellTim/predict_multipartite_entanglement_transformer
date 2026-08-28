
import os
import pickle
import numpy as np


# CONFIG

SPLIT_SEED = 42
TRAIN_RATIO = 0.8
BASE_DIR = "GeneratedCircuits"


def stratified_split_per_qubit(qubits_to_split, total_per_qubit=10000):
    """
    Stratified split: untuk tiap qubit count, split 80:20 dengan seed sama.
    Return train_idx_global, test_idx_global (untuk Mix).
    """
    train_indices_global = []
    test_indices_global = []
    
    rng = np.random.default_rng(SPLIT_SEED)
    
    for q_idx, qubit in enumerate(qubits_to_split):
        
        start_idx = q_idx * total_per_qubit
        end_idx = (q_idx + 1) * total_per_qubit
        
        local_indices = np.arange(start_idx, end_idx)
        rng.shuffle(local_indices)
        
        n_train = int(np.floor(TRAIN_RATIO * total_per_qubit))
        train_indices_global.extend(local_indices[:n_train].tolist())
        test_indices_global.extend(local_indices[n_train:].tolist())
    
    return np.array(train_indices_global), np.array(test_indices_global)


def simple_split(total_len):
    """Random 80:20 split untuk single qubit dataset"""
    rng = np.random.default_rng(SPLIT_SEED)
    indices = np.arange(total_len)
    rng.shuffle(indices)
    
    n_train = int(np.floor(TRAIN_RATIO * total_len))
    return indices[:n_train], indices[n_train:]


def process_qubit(qubit_label):
    """Generate train/test indices untuk satu qubit config"""
    print(f"\n{'='*60}")
    print(f"⚙️ Splitting Qubit-{qubit_label}")
    print(f"{'='*60}")
    
    folder = f"{BASE_DIR}/qubit-{qubit_label}/Graph_Entanglement"
    
    # Load total length
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    total_len = len(graphs)
    print(f"   Total circuits: {total_len}")
    
    # Strategi split berbeda untuk Mix vs per-qubit
    if qubit_label == "Mix":
        # Mix: 30000 circuits = 10000 (q4) + 10000 (q5) + 10000 (q6)
        # Stratified split per qubit count
        train_idx, test_idx = stratified_split_per_qubit([4, 5, 6])
        print(f"    Stratified split per qubit count")
    else:
        # Per-qubit: simple 80:20 random
        train_idx, test_idx = simple_split(total_len)
        print(f"    Random 80:20 split")
    
    print(f"   Train: {len(train_idx)}, Test: {len(test_idx)}")
    
    # Verifikasi: tidak ada overlap
    overlap = len(set(train_idx.tolist()) & set(test_idx.tolist()))
    assert overlap == 0, f" Train-test overlap: {overlap} circuits!"
    print(f"   ✓ No train-test overlap (verified)")
    
    save_dir = f"{BASE_DIR}/qubit-{qubit_label}"
    train_path = os.path.join(save_dir, "a_train_indices_q1.pkl")
    test_path = os.path.join(save_dir, "a_test_indices_q1.pkl")
    
    with open(train_path, 'wb') as f:
        pickle.dump(train_idx, f)
    with open(test_path, 'wb') as f:
        pickle.dump(test_idx, f)
    
    print(f"   ✓ Saved: {train_path}")
    print(f"   ✓ Saved: {test_path}")


def main():
    print(" Stratified Split Train/Test untuk MW (audit-aligned)")
    print(f"   Seed: {SPLIT_SEED}")
    print(f"   Train ratio: {TRAIN_RATIO}")
    
    for q in ["4", "5", "6", "Mix"]:
        process_qubit(q)
    
    print("\n FINISHED ")
    print("   File output: a_train_indices_q1.pkl, a_test_indices_q1.pkl")


if __name__ == '__main__':
    main()