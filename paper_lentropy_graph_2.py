
import os
import pickle
import numpy as np

BASE_DIR = "GeneratedCircuits"
GRAPH_FOLDER = "Graph_Scott2"
ENT_FOLDER = "Entanglement_Lentropy"
OUT_NAME = "list_lentropy.pkl"

# Sesuai dengan distribusi dataset
TASK_CONFIG = {
    '4': range(10, 30),
    '5': range(15, 35),
    '6': range(20, 40),
}


def load_lentropy_for_qubit(qubit_label):
    """Flatten semua scalar L-entropy per gate-number jadi satu list besar,
    urutannya: gate-N pertama dulu (semua circuit), lalu gate-N+1, dst.
    Pola ini harus match dengan cara list_graph.pkl di-build di paper_scott_graph_2.py."""
    if qubit_label == 'Mix':
        # Mix = concatenation of 4, 5, 6 in order
        all_labels = []
        for q in ['4', '5', '6']:
            labels = load_lentropy_for_qubit(q)
            all_labels.extend(labels)
        return all_labels

    folder = os.path.join(BASE_DIR, f"qubit-{qubit_label}", ENT_FOLDER)
    labels = []
    for gate_num in TASK_CONFIG[qubit_label]:
        path = os.path.join(folder, f"gate-number-{gate_num}.pkl")
        if not os.path.exists(path):
            print(f"   {path} tidak ditemukan, di-skip")
            continue
        with open(path, 'rb') as f:
            scalar_list = pickle.load(f)
        labels.extend(scalar_list)
    return labels


def build_for_qubit(qubit_label):
    print(f"\n  Building {OUT_NAME} for qubit-{qubit_label}")
    graph_dir = os.path.join(BASE_DIR, f"qubit-{qubit_label}", GRAPH_FOLDER)
    graph_path = os.path.join(graph_dir, 'list_graph.pkl')
    adj_path = os.path.join(graph_dir, 'list_adj.pkl')

    if not os.path.exists(graph_path) or not os.path.exists(adj_path):
        print(f"   list_graph.pkl atau list_adj.pkl tidak ditemukan di {graph_dir}")
        print(f"   Jalankan paper_scott_graph_2.py dulu untuk generate graph encoding.")
        return False

    with open(graph_path, 'rb') as f:
        graphs = pickle.load(f)
    with open(adj_path, 'rb') as f:
        adjs = pickle.load(f)

    labels = load_lentropy_for_qubit(qubit_label)

    if len(labels) != len(graphs):
        print(f"   MISMATCH: graphs={len(graphs)}, labels={len(labels)}")
        print(f"   Pastikan urutan flatten di paper_scott_graph_2.py sama dengan paper_lentropy_calc.py")
        return False

    bundled = [(g, a, float(l)) for g, a, l in zip(graphs, adjs, labels)]
    out_path = os.path.join(graph_dir, OUT_NAME)
    with open(out_path, 'wb') as f:
        pickle.dump(bundled, f)
    print(f"   Saved {out_path}  (N={len(bundled)}, range=[{min(labels):.4f}, {max(labels):.4f}])")
    return True


def main():
    for q in ['4', '5', '6', 'Mix']:
        build_for_qubit(q)
    print("\n selesai.")


if __name__ == "__main__":
    main()