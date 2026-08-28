
import os, sys, math, pickle, glob, argparse
import numpy as np
import torch

def u3(theta, phi, lam):
    z = torch.zeros_like(theta)
    c = torch.complex(torch.cos(theta/2), z); s = torch.complex(torch.sin(theta/2), z)
    ep = torch.complex(torch.cos(phi), torch.sin(phi))
    el = torch.complex(torch.cos(lam), torch.sin(lam))
    epl = torch.complex(torch.cos(phi+lam), torch.sin(phi+lam))
    r0 = torch.stack([c, -el*s], -1); r1 = torch.stack([ep*s, epl*c], -1)
    return torch.stack([r0, r1], 1)                      # [B,2,2]

def apply_1q(state, U, q, n):
    B = state.shape[0]; a, c = 2**q, 2**(n-1-q)
    st = state.reshape(B, a, 2, c)
    st = torch.einsum('bij,bajc->baic', U, st)
    return st.reshape(B, 2**n)

def apply_cz(state, q1, q2, n):
    idx = torch.arange(state.shape[1], device=state.device)
    b1 = (idx >> (n-1-q1)) & 1; b2 = (idx >> (n-1-q2)) & 1
    return state * torch.where((b1==1)&(b2==1), -1.0, 1.0).to(state.dtype)

def zz_diag(n, q1, q2, device):
    idx = torch.arange(2**n, device=device)
    z1 = 1.0 - 2.0*((idx >> (n-1-q1)) & 1).float()
    z2 = 1.0 - 2.0*((idx >> (n-1-q2)) & 1).float()
    return z1*z2

def circuit_trainability(circuit, n, B=200, device='cpu'):
    n_u3 = sum(1 for g in circuit if int(g[0]) == 1)
    if n_u3 == 0: return None, 0, 0
    n_cz = sum(1 for g in circuit if int(g[0]) == 2)
    theta = (2*math.pi*torch.rand(B, 3*n_u3, device=device)).requires_grad_(True)
    state = torch.zeros(B, 2**n, dtype=torch.complex64, device=device); state[:, 0] = 1.0
    p = 0
    for g in circuit:
        if int(g[0]) == 1:
            U = u3(theta[:, p], theta[:, p+1], theta[:, p+2]); p += 3
            state = apply_1q(state, U, int(g[1]), n)
        elif int(g[0]) == 2:
            state = apply_cz(state, int(g[1]), int(g[2]), n)
    h = zz_diag(n, 0, 1, device)
    C = ((state.conj()*state).real * h).sum(1)          # [B] real cost
    C.sum().backward()
    var = theta.grad.var(dim=0).mean().item()           # mean over params of Var over samples
    return float(var), n_u3, n_cz

def run(base_dir, qubits, n_circ, B, device):
    results = {}
    for q in qubits:
        n = 6 if q == "Mix" else int(q)
        cpath = glob.glob(f"{base_dir}/qubit-{q}/*/list_circuit.pkl")
        if not cpath:
            print(f"  qubit-{q}: list_circuit.pkl tidak ada, skip"); continue
        circuits = pickle.load(open(cpath[0], "rb"))
        idx = np.random.RandomState(0).choice(len(circuits), min(n_circ, len(circuits)), replace=False)
        vals, u3s, czs = [], [], []
        for i in idx:
            c = circuits[i]
            # infer true n for Mix (variable qubit count)
            nn = max((max(int(g[1]), int(g[2])) for g in c if int(g[0])==2), default=n-1) + 1
            nn = max(nn, 2)
            v, nu, nc = circuit_trainability(c, max(nn, n if q!="Mix" else nn), B, device)
            if v is not None and v > 0:
                vals.append(v); u3s.append(nu); czs.append(nc)
        vals = np.array(vals)
        results[q] = dict(vals=vals, u3=np.array(u3s), cz=np.array(czs))
        lo, hi, med = vals.min(), vals.max(), np.median(vals)
        orders = np.log10(hi/lo)
        r_u3 = np.corrcoef(np.log10(vals), u3s)[0,1]
        r_cz = np.corrcoef(np.log10(vals), czs)[0,1]
        print(f"  qubit-{q}: n={len(vals)} | Var(grad) range [{lo:.2e}, {hi:.2e}] "
              f"median {med:.2e} | spread {orders:.1f} orders | "
              f"corr(log var, #U3)={r_u3:+.2f} corr(log var,#CZ)={r_cz:+.2f}")
    return results

def plot(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(results)
    fig, ax = plt.subplots(1, n, figsize=(4.2*n, 3.4), squeeze=False)
    for j, (q, d) in enumerate(results.items()):
        a = ax[0][j]
        a.hist(np.log10(d['vals']), bins=30, color="#4C72B0", edgecolor="white")
        a.set_title(f"qubit-{q}  (spread {np.log10(d['vals'].max()/d['vals'].min()):.1f} orders)")
        a.set_xlabel("log10  Var(dC/dθ)  [local 2-qubit cost]")
        a.set_ylabel("circuits")
    fig.suptitle("Trainability (barren-plateau) range across existing dataset", y=1.02)
    fig.tight_layout(); fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"  saved plot -> {out}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_dir", default="GeneratedCircuits")
    p.add_argument("--qubits", nargs="+", default=["4", "5", "6"])
    p.add_argument("--n_circ", type=int, default=500)
    p.add_argument("--B", type=int, default=200, help="param samples per circuit")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    print(f"Trainability diagnostic | {a.n_circ} circuits/qubit | B={a.B} samples | device={a.device}")
    res = run(a.base_dir, a.qubits, a.n_circ, a.B, a.device)
    if not res: print("No data."); return
    os.makedirs("a_results_trainability", exist_ok=True)
    plot(res, "a_results_trainability/trainability_range.png")
    # overall verdict
    all_orders = [np.log10(d['vals'].max()/d['vals'].min()) for d in res.values()]
    m = float(np.mean(all_orders))
    print(f"\n{'='*70}\n VERDICT: mean spread {m:.1f} orders of magnitude")
    if m >= 2.0:
        print(" -> WIDE range. Trainability is worth pursuing on THIS dataset. ✓")
    elif m >= 1.0:
        print(" -> MODERATE. Usable but correlation signal may be weak; consider richer dataset.")
    else:
        print(" -> NARROW. Trainability prediction would be near-trivial and the")
        print("    entanglement-trainability correlation likely undetectable here.")
        print("    => a dataset reaching the barren regime (higher n / more randomness) is needed.")
    print('='*70)

if __name__ == '__main__':
    main()