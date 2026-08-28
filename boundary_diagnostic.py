

import os
import sys
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_transformer import TransformerPredictor

# CONFIG
SEEDS = list(range(0, 10000, 1000))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
OUTPUT_DIR = "a_results_boundary_diagnostic"

# Model configs
Q1_MODEL_DIR = "a_Model_Entanglement_Q1"
Q2_MODEL_DIR = "a_Model_Scott2_Q2"
Q1_GRAPH_FOLDER = "Graph_Entanglement"
Q2_GRAPH_FOLDER = "Graph_Scott2"
Q1_LABEL_FILE = "list_ent.pkl"
Q2_LABEL_FILE = "list_scott2.pkl"


class EvalModelArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = False
    dropratio = 0.0


def load_data(qubit_label, graph_folder, label_file, metric_short):
    """Load ground truth and test indices for a given qubit/metric"""
    folder = f"{BASE_DIR}/qubit-{qubit_label}/{graph_folder}"
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    with open(os.path.join(folder, label_file), 'rb') as f:
        labels_raw = pickle.load(f)
    targets = np.array([item[2] for item in labels_raw], dtype=np.float32)
    
    qubit_dir = f"{BASE_DIR}/qubit-{qubit_label}"
    with open(os.path.join(qubit_dir, f"a_test_indices_{metric_short}.pkl"), 'rb') as f:
        test_idx = pickle.load(f)
    
    return graphs, adjs, targets, test_idx


def predict_with_seed(qubit_label, seed, model_dir, graphs, adjs, test_idx):
    """Run model with given seed on test set"""
    model = TransformerPredictor(EvalModelArgs()).to(DEVICE)
    model_path = f"{model_dir}/qubit-{qubit_label}/a_model_seed{seed}.pth"
    if not os.path.exists(model_path):
        return None
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()
    
    preds = []
    with torch.no_grad():
        for i in test_idx:
            ops = torch.tensor(graphs[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            adj = torch.tensor(adjs[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            pred = model(ops, adj).cpu().numpy()[0]
            preds.append(pred)
    return np.array(preds)


def aggregate_predictions(qubit_label, model_dir, graphs, adjs, test_idx):
    """Run all 10 seeds, return mean prediction"""
    all_preds = []
    for seed in SEEDS:
        preds = predict_with_seed(qubit_label, seed, model_dir, graphs, adjs, test_idx)
        if preds is not None:
            all_preds.append(preds)
    if len(all_preds) == 0:
        return None
    # Return both: mean across seeds, and all per-seed preds
    return np.mean(all_preds, axis=0), all_preds


def run_diagnostic_for_config(qubit_label, metric_name, model_dir, 
                               graph_folder, label_file, metric_short):
    """Run all diagnostics for one (qubit, metric) combination"""
    print(f"\n{'='*70}")
    print(f"  Diagnostic: {metric_name} — {qubit_label}-qubit")
    print(f"{'='*70}")
    
    graphs, adjs, targets, test_idx = load_data(
        qubit_label, graph_folder, label_file, metric_short
    )
    target_test = targets[test_idx]
    target_train_all = targets[~np.isin(np.arange(len(targets)), test_idx)]
    
    # TEST 1: Ground truth distribution
    print(f"\n[TEST 1] Ground truth distribution (test set):")
    print(f"  Mean:   {target_test.mean():.4f}")
    print(f"  Std:    {target_test.std():.4f}")
    print(f"  Min:    {target_test.min():.4f}")
    print(f"  Max:    {target_test.max():.4f}")
    print(f"  Range:  {target_test.max() - target_test.min():.4f}")
    print(f"  IQR:    {np.percentile(target_test, 75) - np.percentile(target_test, 25):.4f}")
    
    # Get predictions
    mean_preds, all_preds_list = aggregate_predictions(
        qubit_label, model_dir, graphs, adjs, test_idx
    )
    if mean_preds is None:
        print("  No models found, skipping")
        return None
    
    # TEST 2: Naive baseline comparison
    print(f"\n[TEST 2] Naive baseline comparison:")
    train_mean = target_train_all.mean()
    naive_preds = np.full_like(target_test, train_mean)
    naive_rmse = np.sqrt(mean_squared_error(target_test, naive_preds))
    model_rmse = np.sqrt(mean_squared_error(target_test, mean_preds))
    
    print(f"  Naive 'predict-train-mean' RMSE: {naive_rmse:.5f}")
    print(f"  Model RMSE (10-seed mean):       {model_rmse:.5f}")
    print(f"  Improvement ratio:               {naive_rmse/model_rmse:.2f}x")
    print(f"  Skill score (1 - model/naive):   {1 - model_rmse/naive_rmse:.4f}")
    print(f"  Interpretation: skill score > 0.30 indicates genuine learning")
    print(f"                  skill score < 0.10 suggests boundary compression")
    
    # TEST 3: Prediction variance analysis
    print(f"\n[TEST 3] Prediction variance analysis:")
    true_var = target_test.var()
    pred_var = mean_preds.var()
    var_ratio = pred_var / true_var if true_var > 0 else 0
    
    print(f"  Var(ground truth): {true_var:.6f}")
    print(f"  Var(predictions):  {pred_var:.6f}")
    print(f"  Variance ratio:    {var_ratio:.4f}")
    print(f"  Interpretation: ratio close to 1.0 = tracks distribution")
    print(f"                  ratio close to 0.0 = collapses to mean")
    
    # Bonus: Pearson correlation
    pearson_r = np.corrcoef(target_test, mean_preds)[0, 1]
    print(f"  Pearson r:         {pearson_r:.4f}")
    print(f"  R^2 (linear):      {pearson_r**2:.4f}")
    
    # Return results
    return {
        'qubit': qubit_label,
        'metric': metric_name,
        'true_mean': target_test.mean(),
        'true_std': target_test.std(),
        'true_range': target_test.max() - target_test.min(),
        'true_iqr': np.percentile(target_test, 75) - np.percentile(target_test, 25),
        'naive_rmse': naive_rmse,
        'model_rmse': model_rmse,
        'skill_score': 1 - model_rmse/naive_rmse,
        'improvement_ratio': naive_rmse / model_rmse,
        'true_var': true_var,
        'pred_var': pred_var,
        'var_ratio': var_ratio,
        'pearson_r': pearson_r,
        'targets': target_test,
        'predictions': mean_preds,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    results = []
    
    # Run Q2 for all qubits (main focus)
    for q in ["4", "5", "6"]:
        r = run_diagnostic_for_config(
            q, "Q2 (Scott Order-2)", Q2_MODEL_DIR, 
            Q2_GRAPH_FOLDER, Q2_LABEL_FILE, "q2"
        )
        if r: results.append(r)
    
    # Run Q1 for all qubits (control: no boundary effect)
    for q in ["4", "5", "6"]:
        r = run_diagnostic_for_config(
            q, "Q1 (Meyer-Wallach)", Q1_MODEL_DIR,
            Q1_GRAPH_FOLDER, Q1_LABEL_FILE, "q1"
        )
        if r: results.append(r)
    
    # Final summary table
    print(f"\n\n{'='*80}")
    print(f"  SUMMARY TABLE — Boundary Effect Diagnostic")
    print(f"{'='*80}")
    print(f"\n{'Metric':<8} {'Qubit':<7} {'True Std':<10} {'Naive RMSE':<12} {'Model RMSE':<12} {'Skill':<8} {'Var Ratio':<10}")
    print("-" * 80)
    for r in results:
        print(f"{r['metric'][:6]:<8} {r['qubit']:<7} {r['true_std']:.5f}    {r['naive_rmse']:.5f}      {r['model_rmse']:.5f}      {r['skill_score']:.3f}    {r['var_ratio']:.4f}")
    
    # Save CSV
    import csv as csv_mod
    csv_path = os.path.join(OUTPUT_DIR, "boundary_diagnostic_summary.csv")
    if results:
        fields = ['metric', 'qubit', 'true_mean', 'true_std', 'true_range', 'true_iqr',
                  'naive_rmse', 'model_rmse', 'skill_score', 'improvement_ratio',
                  'true_var', 'pred_var', 'var_ratio', 'pearson_r']
        with open(csv_path, 'w', newline='') as f:
            w = csv_mod.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in results:
                w.writerow({k: r[k] for k in fields})
        print(f"\n  Summary CSV saved: {csv_path}")
    
    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Row 1: Q2 distributions and skill
    for col, qubit in enumerate(["4", "5", "6"]):
        ax = axes[0, col]
        q2_result = next((r for r in results if r['metric'].startswith('Q2') and r['qubit']==qubit), None)
        if q2_result:
            ax.hist(q2_result['targets'], bins=30, alpha=0.5, label='Ground truth', color='steelblue')
            ax.hist(q2_result['predictions'], bins=30, alpha=0.5, label='Predictions', color='coral')
            ax.axvline(q2_result['true_mean'], color='red', linestyle='--', 
                      label=f"Mean={q2_result['true_mean']:.3f}")
            ax.set_title(f'$Q_2$ — {qubit}-qubit\nstd={q2_result["true_std"]:.4f}, skill={q2_result["skill_score"]:.2f}')
            ax.set_xlabel('$Q_2$ value')
            ax.set_ylabel('Count')
            ax.legend(fontsize=8)
    
    # Row 2: Q1 distributions (control)
    for col, qubit in enumerate(["4", "5", "6"]):
        ax = axes[1, col]
        q1_result = next((r for r in results if r['metric'].startswith('Q1') and r['qubit']==qubit), None)
        if q1_result:
            ax.hist(q1_result['targets'], bins=30, alpha=0.5, label='Ground truth', color='steelblue')
            ax.hist(q1_result['predictions'], bins=30, alpha=0.5, label='Predictions', color='coral')
            ax.axvline(q1_result['true_mean'], color='red', linestyle='--',
                      label=f"Mean={q1_result['true_mean']:.3f}")
            ax.set_title(f'$Q_1$ — {qubit}-qubit (control)\nstd={q1_result["true_std"]:.4f}, skill={q1_result["skill_score"]:.2f}')
            ax.set_xlabel('$Q_1$ value')
            ax.set_ylabel('Count')
            ax.legend(fontsize=8)
    
    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, "boundary_diagnostic_distributions.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  disimpan {fig_path}")


if __name__ == '__main__':
    main()