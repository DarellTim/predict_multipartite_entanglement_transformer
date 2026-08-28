

import os
import pickle
import numpy as np

OLD_FEAT_DIM = 10
NEW_FEAT_DIM = 12
OLD_MAX_NODES = 41
NEW_MAX_NODES = 70

BASE = "GeneratedCircuits"
QUBITS = ["4", "5", "6"]


def repad_feat(feat):
    """Convert (41, 10) → (70, 12) by padding with zeros."""
    feat = np.array(feat, dtype=np.float32)
    if feat.shape != (OLD_MAX_NODES, OLD_FEAT_DIM):
        raise ValueError(f"Unexpected feat shape: {feat.shape}")
    new = np.zeros((NEW_MAX_NODES, NEW_FEAT_DIM), dtype=np.float32)
    # Copy gate type features (first 4 cols) directly
    new[:OLD_MAX_NODES, :4] = feat[:, :4]
    # Copy qubit features (cols 4..9 → 4..9, leaving 10, 11 zero for q6, q7)
    new[:OLD_MAX_NODES, 4:10] = feat[:, 4:10]
    return new


def repad_adj(adj):
    """Convert (41, 41) → (70, 70) by zero-padding."""
    adj = np.array(adj, dtype=np.float32)
    if adj.shape != (OLD_MAX_NODES, OLD_MAX_NODES):
        raise ValueError(f"Unexpected adj shape: {adj.shape}")
    new = np.zeros((NEW_MAX_NODES, NEW_MAX_NODES), dtype=np.float32)
    new[:OLD_MAX_NODES, :OLD_MAX_NODES] = adj
    return new


def repad_folder(qubit_label, graph_folder):
    """Repad one (qubit, metric_folder) combination."""
    folder = os.path.join(BASE, f"qubit-{qubit_label}", graph_folder)
    
    print(f"\nProcessing {folder}...")
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    
    print(f"  Loaded {len(graphs)} circuits")
    print(f"  Original shapes: graph={np.array(graphs[0]).shape}, adj={np.array(adjs[0]).shape}")
    
    new_graphs = [repad_feat(g) for g in graphs]
    new_adjs = [repad_adj(a) for a in adjs]
    
    # Save with _padded suffix to avoid overwriting originals
    with open(os.path.join(folder, 'list_graph_padded.pkl'), 'wb') as f:
        pickle.dump(new_graphs, f)
    with open(os.path.join(folder, 'list_adj_padded.pkl'), 'wb') as f:
        pickle.dump(new_adjs, f)
    
    print(f"  New shapes: graph={new_graphs[0].shape}, adj={new_adjs[0].shape}")
    print(f"  Saved as list_graph_padded.pkl, list_adj_padded.pkl")


def main():
    print(f"Repadding from {OLD_MAX_NODES}x{OLD_FEAT_DIM} → {NEW_MAX_NODES}x{NEW_FEAT_DIM}")
    
    for q in QUBITS:
        repad_folder(q, "Graph_Entanglement")
        repad_folder(q, "Graph_Scott2")
    
    print("\nAll datasets repadded. Use list_graph_padded.pkl and list_adj_padded.pkl")
    print("for training the padded model.")


if __name__ == '__main__':
    main()