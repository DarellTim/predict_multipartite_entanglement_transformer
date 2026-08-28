
import os, sys, glob, pickle, argparse, csv
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a_qig_train_v2 import METRIC_CFG, MArgs, load
from paper_model_qig_v2 import QIGModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = list(range(0, 10000, 1000))


def median_seed_model(metric, qubit, dims, base_dir):
    root = f"{METRIC_CFG[metric]['root']}_qig_fusion"
    folder = f"{root}/qubit-{qubit}"
    # pick seed with median final test loss (from history), fallback to first available
    losses = {}
    for s in SEEDS:
        hp = os.path.join(folder, f"a_history_seed{s}.pkl")
        mp = os.path.join(folder, f"a_model_seed{s}.pth")
        if os.path.exists(hp) and os.path.exists(mp):
            try: losses[s] = pickle.load(open(hp, "rb"))["test_loss"][-1]
            except Exception: pass
    avail = sorted(glob.glob(os.path.join(folder, "a_model_seed*.pth")))
    if not avail: return None
    if losses:
        med_seed = sorted(losses, key=losses.get)[len(losses)//2]
        path = os.path.join(folder, f"a_model_seed{med_seed}.pth")
    else:
        path = avail[0]
    m = QIGModel(MArgs("fusion", dims)).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE)); m.eval()
    return m


@torch.no_grad()
def predict(model, g, a, qn, qa, idx, chunk=512):
    out = []
    for s in range(0, len(idx), chunk):
        sub = idx[s:s+chunk]
        BO = torch.tensor(np.array([np.array(g[i])  for i in sub]), dtype=torch.float32, device=DEVICE)
        BA = torch.tensor(np.array([np.array(a[i])  for i in sub]), dtype=torch.float32, device=DEVICE)
        QN = torch.tensor(np.array([np.array(qn[i]) for i in sub]), dtype=torch.float32, device=DEVICE)
        QA = torch.tensor(np.array([np.array(qa[i]) for i in sub]), dtype=torch.float32, device=DEVICE)
        out.append(model(BO, BA, QN, QA).cpu().numpy())
    return np.concatenate(out)


def qas_metrics(y_true, y_pred):
    N = len(y_true)
    order_true = np.argsort(-y_true)          # best-first by truth
    order_pred = np.argsort(-y_pred)          # best-first by surrogate
    rank_true = {idx: r for r, idx in enumerate(order_true)}
    res = {}
    # recall@k and enrichment for several fractions
    for q in [0.01, 0.05, 0.10, 0.20]:
        k = max(1, int(round(q * N)))
        true_top = set(order_true[:k]); pred_top = set(order_pred[:k])
        recall = len(true_top & pred_top) / k
        precision = recall                    # equal-size sets -> precision == recall
        enrichment = precision / q
        res[f"recall@{int(q*100)}%"] = recall
        res[f"enrichment@{int(q*100)}%"] = enrichment
    # funnel/regret vs number simulated (k)
    ks = np.unique(np.clip((np.array([0.005,0.01,0.02,0.05,0.1,0.2,0.3])*N).astype(int), 1, N))
    gmax = y_true.max()
    regret = [gmax - y_true[order_pred[:k]].max() for k in ks]
    # simulations to recover a target fraction of true-top-10% (surrogate-ranked vs random)
    k10 = max(1, int(0.10*N)); true_top10 = set(order_true[:k10])
    found_surr = np.cumsum([1 if order_pred[i] in true_top10 else 0 for i in range(N)])
    target = 0.9 * k10
    sims_surr = int(np.searchsorted(found_surr, target) + 1)
    sims_rand = int(round(target / (k10 / N)))   # expected draws at base rate
    res["_ks"] = ks; res["_regret"] = np.array(regret); res["_N"] = N
    res["sims_surrogate_90pct_top10"] = sims_surr
    res["sims_random_90pct_top10"] = sims_rand
    res["sim_speedup"] = sims_rand / max(sims_surr, 1)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metric", default="q2", choices=["q1", "q2"])
    p.add_argument("--qubits", nargs="+", default=["4","5","6","7","8","Mix"])
    p.add_argument("--base_dir", default="GeneratedCircuits")
    A = p.parse_args()
    os.makedirs("a_results_qas", exist_ok=True)
    rows = []; funnels = {}
    hdr = f"{'qubit':6}{'N':6}{'R@1%':>8}{'R@5%':>8}{'R@10%':>9}{'EF@10%':>9}{'sims_surr':>11}{'sims_rand':>11}{'speedup':>9}"
    print(f"\n{'='*90}\n QAS-utility demo — {A.metric.upper()} fusion surrogate\n{'='*90}\n{hdr}\n{'-'*len(hdr)}")
    for q in A.qubits:
        try: data = load(A.metric, q, A.base_dir)
        except SystemExit: print(f"  q{q}: data/QIG belum ada, skip"); continue
        g,a,qn,qa,t,tr,te,dims = data
        model = median_seed_model(A.metric, q, dims, A.base_dir)
        if model is None: print(f"  q{q}: no fusion model, skip"); continue
        y_true = t[te]; y_pred = predict(model, g, a, qn, qa, te)
        R = qas_metrics(y_true, y_pred); funnels[q] = R
        print(f"{q:6}{R['_N']:<6}{R['recall@1%']:>8.2f}{R['recall@5%']:>8.2f}{R['recall@10%']:>9.2f}"
              f"{R['enrichment@10%']:>9.2f}{R['sims_surrogate_90pct_top10']:>11}"
              f"{R['sims_random_90pct_top10']:>11}{R['sim_speedup']:>9.1f}x")
        rows.append([A.metric, q, R['_N'], R['recall@1%'], R['recall@5%'], R['recall@10%'],
                     R['recall@20%'], R['enrichment@10%'],
                     R['sims_surrogate_90pct_top10'], R['sims_random_90pct_top10'], R['sim_speedup']])
    print("-"*len(hdr))
    # CSV
    out = f"a_results_qas/qas_utility_{A.metric}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["metric","qubit","N","recall@1%","recall@5%","recall@10%",
            "recall@20%","enrichment@10%","sims_surrogate","sims_random","sim_speedup"]); w.writerows(rows)
    # figure: funnel/regret curves
    if funnels:
        fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
        for q, R in funnels.items():
            frac = R['_ks'] / R['_N'] * 100
            ax.plot(frac, R['_regret'], marker='o', ms=4, label=f"qubit-{q}")
        ax.set_xlabel("% of candidate circuits simulated (surrogate-ranked)")
        ax.set_ylabel(f"Regret  (best true {A.metric.upper()} missed)")
        ax.set_title(f"QAS funnel: simulate only the surrogate's top picks ({A.metric.upper()})")
        ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
        fig.savefig(f"a_results_qas/qas_funnel_{A.metric}.png", dpi=140, bbox_inches="tight")
        print(f" Saved {out} + a_results_qas/qas_funnel_{A.metric}.png")

if __name__ == '__main__':
    main()