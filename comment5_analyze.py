

import os
import csv
import numpy as np
from scipy import stats

GNN_BASE = "a_results_comment5_gnn"
MODELS = ['GCN', 'GAT']
METRICS = ['Q1', 'Q2']
QUBITS = ['4', '5', '6', 'Mix']

# Transformer 10-seed RMSE means/stds from your provided CSVs (Comment #2)
# (directed DAG-Transformer, the paper's main model)
TRANSFORMER = {
    ('Q1', '4'):   (0.0593, 0.0023),
    ('Q1', '5'):   (0.0592, 0.0013),
    ('Q1', '6'):   (0.0554, 0.0008),
    ('Q1', 'Mix'): (0.0548, 0.0013),
    ('Q2', '4'):   (0.0513, 0.0017),
    ('Q2', '5'):   (0.0565, 0.0017),
    ('Q2', '6'):   (0.0544, 0.0011),
    ('Q2', 'Mix'): (0.0505, 0.0013),
}


def load_gnn(model, metric, qubit):
    path = os.path.join(GNN_BASE, model, metric, f"{qubit}_log.csv")
    if not os.path.exists(path):
        return None
    rmses = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rmses.append(float(row['rmse']))
    return np.array(rmses)


def main():
    print("="*100)
    print("  COMMENT #5 — Head-to-Head Benchmark: DAG-Transformer vs GCN vs GAT")
    print("  (identical split, 10 seeds, 100 epochs)")
    print("="*100)
    print(f"\n{'Metric':<7} {'Qubit':<6} {'Transformer':<18} {'GCN':<22} {'GAT':<22}")
    print("-"*100)

    table_rows = []
    for metric in METRICS:
        for qubit in QUBITS:
            tf_mean, tf_std = TRANSFORMER[(metric, qubit)]
            gcn = load_gnn('GCN', metric, qubit)
            gat = load_gnn('GAT', metric, qubit)

            def fmt(arr, tf_mean):
                if arr is None:
                    return "(missing)"
                m, s = arr.mean(), arr.std(ddof=1)
                delta_pct = 100*(m - tf_mean)/tf_mean
                return f"{m:.4f}±{s:.4f} ({delta_pct:+.1f}%)"

            print(f"{metric:<7} {qubit:<6} {tf_mean:.4f}±{tf_std:.4f}      "
                  f"{fmt(gcn, tf_mean):<22} {fmt(gat, tf_mean):<22}")

            row = {'metric': metric, 'qubit': qubit,
                   'transformer_rmse': tf_mean, 'transformer_std': tf_std}
            if gcn is not None:
                row['gcn_rmse'] = gcn.mean(); row['gcn_std'] = gcn.std(ddof=1)
                row['gcn_delta_pct'] = 100*(gcn.mean()-tf_mean)/tf_mean
            if gat is not None:
                row['gat_rmse'] = gat.mean(); row['gat_std'] = gat.std(ddof=1)
                row['gat_delta_pct'] = 100*(gat.mean()-tf_mean)/tf_mean
            table_rows.append(row)

    # Save
    os.makedirs(GNN_BASE, exist_ok=True)
    out_csv = os.path.join(GNN_BASE, "benchmark_comparison.csv")
    if table_rows:
        fields = ['metric','qubit','transformer_rmse','transformer_std',
                  'gcn_rmse','gcn_std','gcn_delta_pct',
                  'gat_rmse','gat_std','gat_delta_pct']
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in table_rows:
                w.writerow({k: r.get(k, '') for k in fields})
    print(f"\nBenchmark CSV saved: {out_csv}")

    # Summary
    print("\n" + "="*100)
    print("  SUMMARY")
    print("="*100)
    for model in MODELS:
        deltas = []
        wins = 0; total = 0
        for metric in METRICS:
            for qubit in QUBITS:
                arr = load_gnn(model, metric, qubit)
                if arr is None: continue
                tf_mean, _ = TRANSFORMER[(metric, qubit)]
                d = 100*(arr.mean()-tf_mean)/tf_mean
                deltas.append(d)
                if tf_mean < arr.mean(): wins += 1
                total += 1
        if deltas:
            print(f"\n  Transformer vs {model}:")
            print(f"    Avg RMSE difference: {np.mean(deltas):+.1f}% ({model} relative to Transformer)")
            print(f"    Transformer wins in {wins}/{total} configurations")
            if np.mean(deltas) > 0:
                print(f"    => Transformer is on average {np.mean(deltas):.1f}% more accurate than {model}")


if __name__ == '__main__':
    main()