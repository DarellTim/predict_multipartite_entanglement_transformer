

import os
import sys
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
import copy
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from padded_model import PaddedTransformerPredictor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
MIX_MODEL_DIR = "a_results_padded_mix"
OUTPUT_DIR = "a_results_comment6_fewshot"
MAX_NODES = 70
FEAT_DIM = 12

K_VALUES = [0, 25, 50, 100, 150]
FT_EPOCHS = 50
FT_LR = 5e-4
PRETRAIN_SEED = 0  # which Mix model to start from


class ModelArgs:
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = False
    dropratio = 0.0


def load_8q(metric):
    folder = f"{BASE_DIR}/qubit-8/{'Graph_Entanglement' if metric=='Q1' else 'Graph_Scott2'}"
    lf = 'list_ent.pkl' if metric == 'Q1' else 'list_scott2.pkl'
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        g = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        a = pickle.load(f)
    with open(os.path.join(folder, lf), 'rb') as f:
        lab = pickle.load(f)
    t = np.array([x[2] for x in lab], dtype=np.float32)
    return np.array(g, dtype=np.float32), np.array(a, dtype=np.float32), t


def get_train_mean(metric):
    lf = 'list_ent.pkl' if metric == 'Q1' else 'list_scott2.pkl'
    gf = 'Graph_Entanglement' if metric == 'Q1' else 'Graph_Scott2'
    vals = []
    for q in ['4', '5', '6']:
        with open(f"{BASE_DIR}/qubit-{q}/{gf}/{lf}", 'rb') as f:
            vals.extend([x[2] for x in pickle.load(f)])
    return float(np.mean(vals))


def evaluate(model, g, a, t):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(len(g)):
            gg = torch.tensor(g[i]).unsqueeze(0).to(DEVICE)
            aa = torch.tensor(a[i]).unsqueeze(0).to(DEVICE)
            preds.append(float(model(gg, aa).cpu().numpy()[0]))
    preds = np.array(preds)
    rmse = float(np.sqrt(np.mean((preds - t)**2)))
    rho = float(spearmanr(t, preds)[0]) if len(t) > 2 else float('nan')
    return rmse, rho, preds


def fine_tune(model, g, a, t, epochs, lr):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    gg = torch.tensor(g).to(DEVICE)
    aa = torch.tensor(a).to(DEVICE)
    tt = torch.tensor(t).to(DEVICE)
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(gg, aa)
        loss = loss_fn(pred, tt)
        loss.backward()
        opt.step()
    return model


def load_pretrained(metric):
    path = os.path.join(MIX_MODEL_DIR, metric, f"padded_mix_seed{PRETRAIN_SEED}.pth")
    model = PaddedTransformerPredictor(ModelArgs(), max_nodes=MAX_NODES, feat_dim=FEAT_DIM).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model


def fresh_model():
    return PaddedTransformerPredictor(ModelArgs(), max_nodes=MAX_NODES, feat_dim=FEAT_DIM).to(DEVICE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metric', required=True, choices=['Q1', 'Q2'])
    ap.add_argument('--n_repeats', type=int, default=3, help='repeats per k for error bars')
    args = ap.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    g, a, t = load_8q(args.metric)
    n = len(g)
    print(f"Loaded {n} 8-qubit circuits for {args.metric}")
    if n < 250:
        print(f"  WARNING: only {n} circuits. Re-run generate_8qubit_pilot.py with")
        print(f"  --n_circuits 600 for a proper few-shot train/test split.")

    train_mean = get_train_mean(args.metric)
    print(f"  Training (4/5/6q) mean = {train_mean:.4f}")

    # Fixed held-out test set (last 100 circuits)
    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    test_idx = perm[-100:]
    pool_idx = perm[:-100]  # fine-tuning pool
    gt, at, tt = g[test_idx], a[test_idx], t[test_idx]
    print(f"  Test set: {len(test_idx)}, Fine-tune pool: {len(pool_idx)}")

    naive_rmse = float(np.sqrt(np.mean((train_mean - tt)**2)))
    print(f"  Naive (train-mean) RMSE on test: {naive_rmse:.5f}\n")

    rows = []
    print(f"{'k':<6} {'mode':<12} {'RMSE':<18} {'skill':<10} {'rho':<8}")
    print("-"*60)

    for k in K_VALUES:
        for rep in range(args.n_repeats):
            # Sample k fine-tune examples
            if k > 0:
                ft_idx = rng.choice(pool_idx, size=min(k, len(pool_idx)), replace=False)
                gf, af, tf = g[ft_idx], a[ft_idx], t[ft_idx]

            # --- Pretrained (transfer) ---
            model = load_pretrained(args.metric)
            if k > 0:
                model = fine_tune(model, gf, af, tf, FT_EPOCHS, FT_LR)
            rmse, rho, _ = evaluate(model, gt, at, tt)
            skill = 1 - rmse/naive_rmse
            rows.append({'k': k, 'mode': 'pretrained', 'rep': rep,
                         'rmse': rmse, 'skill': skill, 'rho': rho})

            # --- From scratch (no pretraining) — only for k>0 ---
            if k > 0:
                model_s = fresh_model()
                model_s = fine_tune(model_s, gf, af, tf, FT_EPOCHS*2, FT_LR*2)
                rmse_s, rho_s, _ = evaluate(model_s, gt, at, tt)
                skill_s = 1 - rmse_s/naive_rmse
                rows.append({'k': k, 'mode': 'scratch', 'rep': rep,
                             'rmse': rmse_s, 'skill': skill_s, 'rho': rho_s})

        # Print aggregated
        for mode in ['pretrained', 'scratch']:
            sub = [r for r in rows if r['k'] == k and r['mode'] == mode]
            if not sub: continue
            rm = np.mean([s['rmse'] for s in sub])
            rs = np.std([s['rmse'] for s in sub], ddof=1) if len(sub) > 1 else 0
            sk = np.mean([s['skill'] for s in sub])
            ro = np.mean([s['rho'] for s in sub])
            tag = 'zero-shot' if (k == 0 and mode == 'pretrained') else mode
            print(f"{k:<6} {tag:<12} {rm:.5f}±{rs:.5f}    {sk:+.3f}     {ro:.3f}")

    # Save
    csv_path = os.path.join(OUTPUT_DIR, f"fewshot_{args.metric}.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['k', 'mode', 'rep', 'rmse', 'skill', 'rho'])
        w.writeheader(); w.writerows(rows)
    print(f"\nSaved: {csv_path}")

    # Quick verdict
    print(f"\n{'='*60}")
    print(f"  VERDICT — {args.metric}")
    print(f"{'='*60}")
    zs = [r for r in rows if r['k'] == 0 and r['mode'] == 'pretrained']
    best_k = max(K_VALUES)
    bestft = [r for r in rows if r['k'] == best_k and r['mode'] == 'pretrained']
    zs_skill = np.mean([r['skill'] for r in zs])
    ft_skill = np.mean([r['skill'] for r in bestft])
    print(f"  Zero-shot skill:        {zs_skill:+.3f}")
    print(f"  Few-shot (k={best_k}) skill:  {ft_skill:+.3f}")
    if ft_skill > 0.3:
        print(f"  => Few-shot RECOVERS performance. Strong Option-B result.")
    elif ft_skill > 0:
        print(f"  => Few-shot helps but modestly. Partial Option-B result.")
    else:
        print(f"  => Few-shot insufficient at this scale. Fall back to Option A.")


if __name__ == '__main__':
    main()