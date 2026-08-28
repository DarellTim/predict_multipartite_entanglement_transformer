

import os
import sys
import pickle
import argparse
import numpy as np
from itertools import combinations
import matplotlib.pyplot as plt

BASE_DIR = "GeneratedCircuits"
OUTPUT_DIR = "a_results_comment4_tdesign"




def decode_circuit_from_graph(feat, adj, nq, feat_dim):
    """
    Reconstruct gate sequence from one-hot feature matrix + adjacency.
    Feature layout: [Start, U3, CZ, End, q0, q1, ..., q_{nq-1}]
    Returns ordered list of (gate_type, qubit_tuple).
    """
    n_nodes = feat.shape[0]
    gates_with_node = []
    for node in range(n_nodes):
        row = feat[node]
        if row[1] == 1:  # U3
            qubits = tuple(q for q in range(nq) if row[4 + q] == 1)
            if qubits:
                gates_with_node.append((node, 'U3', qubits))
        elif row[2] == 1:  # CZ
            qubits = tuple(q for q in range(nq) if row[4 + q] == 1)
            if len(qubits) == 2:
                gates_with_node.append((node, 'CZ', qubits))
    # Topological order = node index order (DAG built in causal order)
    gates_with_node.sort(key=lambda x: x[0])
    return [(g, q) for _, g, q in gates_with_node]


# =============================================================================
# Simulation
# =============================================================================
def apply_u3(state, qubit, nq, theta, phi, lam):
    c, s = np.cos(theta/2), np.sin(theta/2)
    U = np.array([[c, -np.exp(1j*lam)*s],
                  [np.exp(1j*phi)*s, np.exp(1j*(phi+lam))*c]], dtype=complex)
    st = state.reshape([2]*nq)
    st = np.tensordot(U, st, axes=([1],[qubit]))
    st = np.moveaxis(st, 0, qubit)
    return st.reshape(-1)


def apply_cz(state, q1, q2, nq):
    st = state.reshape([2]*nq)
    idx = [slice(None)]*nq
    idx[q1] = 1; idx[q2] = 1
    st[tuple(idx)] *= -1
    return st.reshape(-1)


def simulate(gates, nq, params):
    state = np.zeros(2**nq, dtype=complex)
    state[0] = 1.0
    u3i = 0
    for gtype, qubits in gates:
        if gtype == 'U3':
            th, ph, la = params[u3i]; u3i += 1
            state = apply_u3(state, qubits[0], nq, th, ph, la)
        else:
            state = apply_cz(state, qubits[0], qubits[1], nq)
    return state


def reduced_dm(state, nq, keep):
    keep = sorted(keep)
    trace = [q for q in range(nq) if q not in keep]
    psi = state.reshape([2]*nq)
    psi = np.transpose(psi, keep + trace)
    dk, dt = 2**len(keep), 2**len(trace)
    psi = psi.reshape(dk, dt)
    return psi @ psi.conj().T


def renyi2_entropy(state, nq, bipartition_size=None):
    """
    S_2 = -log2 Tr(rho_A^2) for a balanced bipartition.
    Default: A = first floor(n/2) qubits.
    """
    if bipartition_size is None:
        bipartition_size = nq // 2
    A = list(range(bipartition_size))
    rho = reduced_dm(state, nq, A)
    purity = np.real(np.trace(rho @ rho))
    purity = max(purity, 1e-12)
    return -np.log2(purity)


def haar_renyi2_page(nq, bipartition_size=None):
    """
    Haar-averaged 2-Renyi entropy approximation.
    For a balanced bipartition with d_A = d_B = 2^(n/2), the Haar-average
    purity is approximately (d_A + d_B)/(d_A*d_B + 1).
    S_2_Haar = -log2(that).
    """
    if bipartition_size is None:
        bipartition_size = nq // 2
    dA = 2**bipartition_size
    dB = 2**(nq - bipartition_size)
    avg_purity = (dA + dB) / (dA*dB + 1)
    return -np.log2(avg_purity)


def frame_potential_2(states):
    """
    F^(2) = E_{i,j} |<psi_i|psi_j>|^4 over an ensemble of state vectors.
    Computed over all pairs (including i=j gives 1, but standard def uses
    distinct ensemble members; we use all ordered pairs i != j for the
    cross terms, matching the integral over two independent draws).
    """
    n = len(states)
    S = np.array(states)  # (n, D)
    # Gram matrix of inner products
    G = S.conj() @ S.T  # (n, n), G[i,j] = <psi_i|psi_j>
    fids = np.abs(G)**4
    # Exclude diagonal (self-overlap = 1) to estimate the off-diagonal integral
    mask = ~np.eye(n, dtype=bool)
    return fids[mask].mean()


def haar_frame_potential_2(nq):
    """Haar value of the 2nd frame potential for states: 2 / (D(D+1))."""
    D = 2**nq
    return 2.0 / (D * (D + 1))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qubit', type=str, default='6')
    parser.add_argument('--metric', type=str, default='Q1', choices=['Q1', 'Q2'])
    parser.add_argument('--n_circuits_per_bin', type=int, default=50)
    parser.add_argument('--n_param_samples', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    nq = int(args.qubit)
    feat_dim = 4 + nq

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    graph_folder = 'Graph_Entanglement' if args.metric == 'Q1' else 'Graph_Scott2'
    folder = f"{BASE_DIR}/qubit-{nq}/{graph_folder}"
    with open(os.path.join(folder, 'list_graph.pkl'), 'rb') as f:
        graphs = pickle.load(f)
    with open(os.path.join(folder, 'list_adj.pkl'), 'rb') as f:
        adjs = pickle.load(f)

    graphs = [np.array(g, dtype=np.float32) for g in graphs]
    adjs = [np.array(a, dtype=np.float32) for a in adjs]

    # Group circuits by depth
    print(f"Decoding {len(graphs)} circuits and computing depths...")
    circuit_by_depth = {}
    for gi, (feat, adj) in enumerate(zip(graphs, adjs)):
        gates = decode_circuit_from_graph(feat, adj, nq, feat_dim)
        if not gates:
            continue
        # Depth = longest path; approximate by counting CZ "layers"
        # Use simple proxy: number of gates as depth surrogate is wrong;
        # instead recompute depth from qubit timeline
        qubit_depth = [0]*nq
        for gtype, qubits in gates:
            d = max(qubit_depth[q] for q in qubits)
            for q in qubits:
                qubit_depth[q] = d + 1
        depth = max(qubit_depth)
        circuit_by_depth.setdefault(depth, []).append(gates)

    depths = sorted(circuit_by_depth.keys())
    print(f"Depth range: {min(depths)} to {max(depths)}")
    print(f"Depths available: {depths}")

    # For each depth bin, compute S_2 and frame potential
    haar_s2 = haar_renyi2_page(nq)
    haar_fp = haar_frame_potential_2(nq)
    print(f"\nHaar S_2 (Page value):       {haar_s2:.4f}")
    print(f"Haar frame potential F^(2):  {haar_fp:.6e}\n")

    results = []
    print(f"{'Depth':<7} {'#circ':<7} {'<S_2>':<10} {'S_2/Haar':<10} {'F^(2)':<14} {'F/Haar':<10}")
    print("-"*70)

    for depth in depths:
        circuits = circuit_by_depth[depth]
        if len(circuits) < 5:
            continue
        # Subsample circuits for this bin
        n_use = min(args.n_circuits_per_bin, len(circuits))
        chosen = [circuits[i] for i in np.random.choice(len(circuits), n_use, replace=False)]

        s2_vals = []
        ensemble_states = []  # for frame potential: one state per (circuit, sample)

        for gates in chosen:
            n_u3 = sum(1 for g, _ in gates if g == 'U3')
            # Sample a few parameter sets per circuit
            n_samp = max(2, args.n_param_samples // n_use)
            for _ in range(n_samp):
                params = np.random.uniform(0, 2*np.pi, size=(n_u3, 3))
                state = simulate(gates, nq, params)
                s2_vals.append(renyi2_entropy(state, nq))
                ensemble_states.append(state)

        mean_s2 = np.mean(s2_vals)
        # Frame potential over the ensemble (cap size for memory)
        if len(ensemble_states) > 300:
            idx = np.random.choice(len(ensemble_states), 300, replace=False)
            ensemble_states = [ensemble_states[i] for i in idx]
        fp = frame_potential_2(ensemble_states)

        s2_ratio = mean_s2 / haar_s2
        fp_ratio = fp / haar_fp

        print(f"{depth:<7} {n_use:<7} {mean_s2:<10.4f} {s2_ratio:<10.4f} {fp:<14.4e} {fp_ratio:<10.2f}")
        results.append({
            'depth': depth, 'n_circuits': n_use,
            'mean_s2': mean_s2, 's2_haar': haar_s2, 's2_ratio': s2_ratio,
            'frame_potential': fp, 'fp_haar': haar_fp, 'fp_ratio': fp_ratio,
        })

    # Save CSV
    import csv
    csv_path = os.path.join(OUTPUT_DIR, f'tdesign_q{nq}_{args.metric}.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\nCSV saved: {csv_path}")

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ds = [r['depth'] for r in results]

    ax = axes[0]
    ax.plot(ds, [r['mean_s2'] for r in results], 'o-', label='Circuit $\\langle S_2 \\rangle$', color='steelblue')
    ax.axhline(haar_s2, color='red', linestyle='--', label=f'Haar (Page) = {haar_s2:.3f}')
    ax.set_xlabel('Circuit depth')
    ax.set_ylabel('Second Renyi entropy $S_2$')
    ax.set_title(f'Level 1: $S_2$ vs Haar ({nq}-qubit)')
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(ds, [r['fp_ratio'] for r in results], 's-', label='$F^{(2)}_{circuit} / F^{(2)}_{Haar}$', color='darkgreen')
    ax.axhline(1.0, color='red', linestyle='--', label='Haar limit (ratio = 1)')
    ax.set_xlabel('Circuit depth')
    ax.set_ylabel('Frame potential ratio')
    ax.set_title(f'Level 2: $F^{{(2)}}$ deviation from Haar ({nq}-qubit)')
    ax.set_yscale('log')
    ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, f'tdesign_q{nq}_{args.metric}.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Figure saved: {fig_path}")

    # Interpretation summary
    print(f"\n{'='*70}")
    print(f"  INTERPRETATION")
    print(f"{'='*70}")
    peak_depth = max(results, key=lambda r: r['mean_s2'])['depth']
    min_fp_ratio = min(r['fp_ratio'] for r in results)
    max_s2_ratio = max(r['s2_ratio'] for r in results)
    print(f"  Peak S_2 at depth: {peak_depth}")
    print(f"  Max S_2/Haar ratio: {max_s2_ratio:.3f} (1.0 = full Haar)")
    print(f"  Min frame-potential ratio: {min_fp_ratio:.2f} (1.0 = exact 2-design)")
    if max_s2_ratio > 0.9 and min_fp_ratio < 2.0:
        print("  => Strong evidence for approximate 2-design formation.")
    elif max_s2_ratio > 0.7:
        print("  => Partial convergence; supports 'approaching' t-design but not full.")
        print("     RECOMMENDATION: soften claim to 'onset of scrambling / partial")
        print("     t-design behaviour' rather than full approximate t-design.")
    else:
        print("  => Weak convergence. RECOMMENDATION: reframe as Page-curve /")
        print("     scrambling behaviour, drop explicit t-design claim.")


if __name__ == '__main__':
    main()