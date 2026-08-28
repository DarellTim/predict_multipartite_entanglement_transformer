

import os
import sys
import pickle
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from padded_model import PaddedTransformerPredictor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
MODEL_DIR = "a_results_padded_mix"
OUTPUT_DIR = "a_results_comment6_zeroshot"
SEEDS = [0, 1000, 2000]
MAX_NODES = 70
FEAT_DIM = 12


class ModelArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = False
    dropratio = 0.0


def load_8qubit_data(metric):
    if metric == 'Q1':
        graph_folder = 'Graph_Entanglement'
        label_file = 'list_ent.pkl'
    else:
        graph_folder = 'Graph_Scott2'
        label_file = 'list_scott2.pkl'
    
    folder = f"{BASE_DIR}/qubit-8/{graph_folder}"
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)
    with open(os.path.join(folder, label_file), 'rb') as f:
        labels_raw = pickle.load(f)
    targets = np.array([item[2] for item in labels_raw], dtype=np.float32)
    
    return np.array(graphs, dtype=np.float32), np.array(adjs, dtype=np.float32), targets


def get_training_mean(metric):
    """
    Compute the mean target value over the 4/5/6-qubit TRAINING data.
    This is what a model that 'only learned to predict the training mean'
    would output for any input, including 8-qubit circuits.

    A proper zero-shot test must check the model beats THIS baseline,
    not the 8-qubit test-set mean (which the model never saw).
    """
    if metric == 'Q1':
        graph_folder = 'Graph_Entanglement'
        label_file = 'list_ent.pkl'
    else:
        graph_folder = 'Graph_Scott2'
        label_file = 'list_scott2.pkl'

    all_targets = []
    for q in ['4', '5', '6']:
        folder = f"{BASE_DIR}/qubit-{q}/{graph_folder}"
        with open(os.path.join(folder, label_file), 'rb') as f:
            labels_raw = pickle.load(f)
        all_targets.extend([item[2] for item in labels_raw])
    all_targets = np.array(all_targets, dtype=np.float32)
    return all_targets.mean(), all_targets.std()


def predict(model, graphs, adjs):
    """Run inference on all circuits."""
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(len(graphs)):
            g = torch.tensor(graphs[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            a = torch.tensor(adjs[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            pred = model(g, a).cpu().numpy()[0]
            preds.append(float(pred))
    return np.array(preds)


def zero_shot_eval(metric):
    print(f"\n{'='*70}")
    print(f"  Zero-Shot 8-Qubit Evaluation — {metric}")
    print(f"{'='*70}")
    
    graphs, adjs, targets = load_8qubit_data(metric)
    print(f"  Loaded {len(graphs)} 8-qubit circuits")
    print(f"  Ground truth {metric}: mean={targets.mean():.4f}, std={targets.std():.4f}")

    # Two naive baselines:
    # (A) IN-DISTRIBUTION mean: train-set (4/5/6q) mean — what a 'predict-train-mean'
    #     model outputs. This is the HONEST zero-shot baseline.
    # (B) ORACLE mean: 8-qubit test-set mean = std(targets). Optimistic; for reference.
    train_mean, train_std = get_training_mean(metric)
    print(f"  Training (4/5/6q) mean={train_mean:.4f}, std={train_std:.4f}")

    naive_rmse_train = np.sqrt(np.mean((train_mean - targets)**2))
    naive_rmse_oracle = targets.std()
    print(f"  Naive RMSE (predict train-mean):  {naive_rmse_train:.5f}  [honest baseline]")
    print(f"  Naive RMSE (predict 8q-mean):     {naive_rmse_oracle:.5f}  [oracle reference]")

    seed_results = []
    all_preds_per_seed = []
    
    for seed in SEEDS:
        model_path = os.path.join(MODEL_DIR, metric, f"padded_mix_seed{seed}.pth")
        if not os.path.exists(model_path):
            print(f"  Missing model: {model_path}")
            continue
        
        model = PaddedTransformerPredictor(
            ModelArgs(), max_nodes=MAX_NODES, feat_dim=FEAT_DIM
        ).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
        
        preds = predict(model, graphs, adjs)
        all_preds_per_seed.append(preds)
        
        rmse = np.sqrt(np.mean((preds - targets)**2))
        rho, _ = spearmanr(targets, preds)
        tau, _ = kendalltau(targets, preds)
        r2 = r2_score(targets, preds)
        pred_bias = preds.mean() - targets.mean()

        skill_train = 1 - rmse / naive_rmse_train
        skill_oracle = 1 - rmse / naive_rmse_oracle

        print(f"  Seed {seed}: RMSE={rmse:.5f}, ρ={rho:.4f}, τ={tau:.4f}, R²={r2:.4f}, "
              f"skill(train)={skill_train:.3f}, skill(oracle)={skill_oracle:.3f}, bias={pred_bias:+.4f}")
        seed_results.append({
            'seed': seed, 'rmse': rmse, 'rho': rho, 'tau': tau, 'r2': r2,
            'naive_rmse_train': naive_rmse_train, 'naive_rmse_oracle': naive_rmse_oracle,
            'skill_train': skill_train, 'skill_oracle': skill_oracle,
            'pred_bias': pred_bias,
        })
    
    if not seed_results:
        return None
    
    # Aggregate
    rmses = [r['rmse'] for r in seed_results]
    rhos = [r['rho'] for r in seed_results]
    taus = [r['tau'] for r in seed_results]
    r2s = [r['r2'] for r in seed_results]
    skills = [r['skill_train'] for r in seed_results]
    skills_oracle = [r['skill_oracle'] for r in seed_results]
    biases = [r['pred_bias'] for r in seed_results]
    
    print(f"\n  AGGREGATE ({len(seed_results)} seeds):")
    print(f"    RMSE:           {np.mean(rmses):.5f} ± {np.std(rmses, ddof=1):.5f}")
    print(f"    ρ:              {np.mean(rhos):.4f} ± {np.std(rhos, ddof=1):.4f}")
    print(f"    τ:              {np.mean(taus):.4f} ± {np.std(taus, ddof=1):.4f}")
    print(f"    R²:             {np.mean(r2s):.4f} ± {np.std(r2s, ddof=1):.4f}")
    print(f"    Skill (train):  {np.mean(skills):.3f} ± {np.std(skills, ddof=1):.3f}  [HONEST — beats predict-train-mean]")
    print(f"    Skill (oracle): {np.mean(skills_oracle):.3f} ± {np.std(skills_oracle, ddof=1):.3f}  [reference]")
    print(f"    Pred bias:      {np.mean(biases):+.4f} ± {np.std(biases, ddof=1):.4f}  [+ = over-predicts]")
    
    # Compute mean prediction across seeds for visualization
    mean_preds = np.mean(all_preds_per_seed, axis=0)
    
    return {
        'metric': metric,
        'targets': targets,
        'mean_preds': mean_preds,
        'rmse_mean': np.mean(rmses), 'rmse_std': np.std(rmses, ddof=1),
        'rho_mean': np.mean(rhos), 'rho_std': np.std(rhos, ddof=1),
        'tau_mean': np.mean(taus), 'tau_std': np.std(taus, ddof=1),
        'r2_mean': np.mean(r2s), 'r2_std': np.std(r2s, ddof=1),
        'skill_train_mean': np.mean(skills), 'skill_train_std': np.std(skills, ddof=1),
        'skill_oracle_mean': np.mean(skills_oracle), 'skill_oracle_std': np.std(skills_oracle, ddof=1),
        'pred_bias_mean': np.mean(biases), 'pred_bias_std': np.std(biases, ddof=1),
        'true_std': targets.std(),
        'naive_rmse_train': naive_rmse_train,
        'naive_rmse_oracle': naive_rmse_oracle,
    }


def scaling_analysis():
    """Empirical scaling: memory and inference time for various max_nodes."""
    print(f"\n{'='*70}")
    print(f"  Scaling Analysis — Memory & Inference Time vs N_g")
    print(f"{'='*70}")
    
    test_sizes = [30, 50, 70, 100, 150, 200]
    results = []
    
    for N in test_sizes:
        try:
            args = ModelArgs()
            model = PaddedTransformerPredictor(
                args, max_nodes=N, feat_dim=FEAT_DIM
            ).to(DEVICE)
            
            # Dummy input
            batch_size = 32
            ops = torch.randn(batch_size, N, FEAT_DIM).to(DEVICE)
            adj = torch.randn(batch_size, N, N).to(DEVICE)
            
            # Warmup
            for _ in range(3):
                _ = model(ops, adj)
            
            # Time inference
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(20):
                _ = model(ops, adj)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = (time.time() - t0) / 20  # avg per forward pass
            
            # Memory (adjacency-dominated)
            adj_mem_mb = (N * N * 4 * batch_size) / (1024**2)  # float32
            param_count = sum(p.numel() for p in model.parameters())
            
            print(f"  N_g={N:<4} t_fwd={dt*1000:.2f}ms  adj_mem={adj_mem_mb:.2f}MB  params={param_count}")
            results.append({
                'N': N, 't_forward_ms': dt*1000,
                'adj_memory_mb': adj_mem_mb, 'params': param_count
            })
            
            del model, ops, adj
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"  N_g={N}: FAILED — {e}")
    
    return results


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Phase 1: Zero-shot eval
    q1_result = zero_shot_eval('Q1')
    q2_result = zero_shot_eval('Q2')
    
    # Phase 2: Scaling analysis
    scaling_results = scaling_analysis()
    
    # Save scaling CSV
    import csv as csv_mod
    if scaling_results:
        with open(os.path.join(OUTPUT_DIR, 'scaling_analysis.csv'), 'w', newline='') as f:
            w = csv_mod.DictWriter(f, fieldnames=['N', 't_forward_ms', 'adj_memory_mb', 'params'])
            w.writeheader()
            w.writerows(scaling_results)
    
    # Save zero-shot CSV
    rows = []
    for r in [q1_result, q2_result]:
        if r is None:
            continue
        rows.append({k: r[k] for k in ['metric', 'rmse_mean', 'rmse_std',
                                        'rho_mean', 'rho_std',
                                        'tau_mean', 'tau_std',
                                        'r2_mean', 'r2_std',
                                        'skill_train_mean', 'skill_train_std',
                                        'skill_oracle_mean', 'skill_oracle_std',
                                        'pred_bias_mean', 'pred_bias_std',
                                        'true_std', 'naive_rmse_train', 'naive_rmse_oracle']})
    if rows:
        with open(os.path.join(OUTPUT_DIR, 'zeroshot_8qubit_summary.csv'), 'w', newline='') as f:
            w = csv_mod.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    
    # Make scatter plots
    if q1_result and q2_result:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, r in zip(axes, [q1_result, q2_result]):
            ax.scatter(r['targets'], r['mean_preds'], alpha=0.5, s=20)
            lo = min(r['targets'].min(), r['mean_preds'].min())
            hi = max(r['targets'].max(), r['mean_preds'].max())
            ax.plot([lo, hi], [lo, hi], 'k--', label='Ideal')
            ax.set_xlabel(f'True {r["metric"]}')
            ax.set_ylabel(f'Predicted {r["metric"]}')
            ax.set_title(f'{r["metric"]} 8-qubit zero-shot\nRMSE={r["rmse_mean"]:.4f}, ρ={r["rho_mean"]:.3f}')
            ax.legend()
            ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'zeroshot_8qubit_scatter.png'), dpi=300)
        plt.close()
    
    print(f"\n\nAll outputs saved to: {OUTPUT_DIR}/")


if __name__ == '__main__':
    main()