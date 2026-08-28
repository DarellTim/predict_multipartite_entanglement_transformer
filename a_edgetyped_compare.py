
import os, sys, glob, argparse, csv
import numpy as np
import torch
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a_edgetyped_train import METRIC_CFG, ModelArgs, load_data
from paper_model_transformer_edgetyped import TransformerPredictor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
QUBITS = ["4", "5", "6", "Mix"]


@torch.no_grad()
def predict(model, graphs, adjs, idx, chunk=512):
    model.eval(); preds = []
    for s in range(0, len(idx), chunk):
        sub = idx[s:s+chunk]
        ops = torch.tensor(np.array([graphs[i] for i in sub]), dtype=torch.float32, device=DEVICE)
        adj = torch.tensor(np.array([adjs[i] for i in sub]), dtype=torch.float32, device=DEVICE)
        preds.append(model(ops, adj).cpu().numpy())
    return np.concatenate(preds)


def eval_folder(model_root, metric, qubit, edge_typed, graphs, adjs, targets, test_idx):
    """Return dict of metric->(mean,std) over all seeds found, or None if no models."""
    folder = f"{model_root}/qubit-{qubit}"
    paths = sorted(glob.glob(os.path.join(folder, "a_model_seed*.pth")))
    if not paths:
        return None, 0
    y_true = targets[test_idx]
    rows = {'RMSE': [], 'R2': [], 'rho': [], 'tau': []}
    margs = ModelArgs(); margs.edge_typed = edge_typed
    for pth in paths:
        model = TransformerPredictor(margs).to(DEVICE)
        model.load_state_dict(torch.load(pth, map_location=DEVICE))
        y_pred = predict(model, graphs, adjs, test_idx)
        rows['RMSE'].append(float(np.sqrt(np.mean((y_pred - y_true) ** 2))))
        rows['R2'].append(float(r2_score(y_true, y_pred)))
        rows['rho'].append(float(spearmanr(y_pred, y_true).correlation))
        rows['tau'].append(float(kendalltau(y_pred, y_true).correlation))
    agg = {k: (float(np.mean(v)), float(np.std(v))) for k, v in rows.items()}
    return agg, len(paths)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metric", choices=["q1", "q2", "all"], default="all")
    p.add_argument("--qubit", choices=QUBITS + ["all"], default="all")
    p.add_argument("--base_dir", default="GeneratedCircuits")
    a = p.parse_args()
    metrics = ["q1", "q2"] if a.metric == "all" else [a.metric]
    qubits = QUBITS if a.qubit == "all" else [a.qubit]

    os.makedirs("a_results_edgetyped", exist_ok=True)
    csv_rows = []
    header = f"{'metric':7}{'qubit':6}{'encoding':10}{'seeds':6}" \
             f"{'RMSE':>18}{'R2':>16}{'rho':>16}{'tau':>16}"

    for metric in metrics:
        root = METRIC_CFG[metric]['model_root']
        print(f"\n{'#'*96}\n#  {metric.upper()}  (baseline = {root}_baseline , typed = {root}_typed)\n{'#'*96}")
        print(header); print("-" * len(header))
        for q in qubits:
            try:
                graphs, adjs, targets, _, test_idx = load_data(metric, q, a.base_dir)
            except SystemExit:
                print(f"  {metric} q{q}: data tidak ada, skip"); continue
            line_printed = False
            res = {}
            for tag, et in [("baseline", False), ("typed", True)]:
                agg, nseed = eval_folder(f"{root}_{tag}", metric, q, et,
                                         graphs, adjs, targets, test_idx)
                if agg is None:
                    print(f"  {metric:7}{q:6}{tag:10}{'-- no trained models found --'}")
                    continue
                res[tag] = agg
                def fmt(k): return f"{agg[k][0]:.4f}±{agg[k][1]:.4f}"
                print(f"{metric:7}{q:6}{tag:10}{nseed:<6}"
                      f"{fmt('RMSE'):>18}{fmt('R2'):>16}{fmt('rho'):>16}{fmt('tau'):>16}")
                csv_rows.append([metric, q, tag, nseed,
                                 agg['RMSE'][0], agg['RMSE'][1], agg['R2'][0], agg['R2'][1],
                                 agg['rho'][0], agg['rho'][1], agg['tau'][0], agg['tau'][1]])
                line_printed = True
            # delta line (typed - baseline)
            if 'baseline' in res and 'typed' in res:
                d_rmse = res['typed']['RMSE'][0] - res['baseline']['RMSE'][0]
                d_rho = res['typed']['rho'][0] - res['baseline']['rho'][0]
                d_tau = res['typed']['tau'][0] - res['baseline']['tau'][0]
                verdict = "typed BETTER" if (d_rmse < 0 and d_rho > 0) else \
                          ("baseline better" if (d_rmse > 0 and d_rho < 0) else "mixed")
                print(f"{'':7}{q:6}{'Δ(typed-base)':10}{'':6}"
                      f"{d_rmse:>+18.4f}{'':>16}{d_rho:>+16.4f}{d_tau:>+16.4f}   [{verdict}]")
            if line_printed:
                print("-" * len(header))

    if csv_rows:
        out = "a_results_edgetyped/edgetyped_comparison.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["metric", "qubit", "encoding", "n_seeds",
                        "RMSE_mean", "RMSE_std", "R2_mean", "R2_std",
                        "rho_mean", "rho_std", "tau_mean", "tau_std"])
            w.writerows(csv_rows)
        print(f"\n Saved: {out}")
    else:
        print("\n Tidak ada model terlatih ditemukann")


if __name__ == '__main__':
    main()