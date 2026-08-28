

import os
import argparse
import pickle
import numpy as np
from itertools import combinations
import time

NQ_TARGET = 8
N_GATES_RANGE = (25, 50)  # gate count range for 8-qubit
MAX_NODES = 70             # padding size: enough for 8-qubit with margin


# =============================================================================
# CIRCUIT GENERATION (matches paper protocol)
# =============================================================================

GATE_TYPES = ['U3', 'CZ']
GATE_TYPE_IDX = {'Start': 0, 'U3': 1, 'CZ': 2, 'End': 3}

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def sample_gate_type():
    """Sample gate type using N(0, 1.35) softmax as in paper."""
    logits = np.random.normal(0, 1.35, size=2)  # [U3_logit, CZ_logit]
    probs = softmax(logits)
    return np.random.choice(['U3', 'CZ'], p=probs)


def sample_qubit_index(nq, exclude=None):
    """Sample qubit index from N(0,1)-truncated."""
    while True:
        idx = int(np.round(np.random.normal(0, 1)))
        idx = idx % nq  # wrap to valid range
        if exclude is None or idx != exclude:
            return idx


def generate_circuit(nq):
    """Generate one circuit. Returns list of (gate_type, qubits, depth)."""
    n_gates = np.random.randint(N_GATES_RANGE[0], N_GATES_RANGE[1] + 1)
    
    gates = []
    qubit_depth = [0] * nq  # current depth on each qubit
    
    # Initial U3 layer requirement (every qubit gets a U3 first)
    for q in range(nq):
        gates.append(('U3', (q,), qubit_depth[q]))
        qubit_depth[q] += 1
    
    # Remaining gates
    while len(gates) < n_gates:
        gtype = sample_gate_type()
        if gtype == 'U3':
            q = sample_qubit_index(nq)
            gates.append(('U3', (q,), qubit_depth[q]))
            qubit_depth[q] += 1
        else:  # CZ — nearest-neighbor linear topology
            q1 = sample_qubit_index(nq)
            # Linear NN: only allow (q1, q1+1) or (q1-1, q1)
            options = []
            if q1 + 1 < nq: options.append((q1, q1 + 1))
            if q1 - 1 >= 0: options.append((q1 - 1, q1))
            if not options:
                continue
            q_pair = options[np.random.randint(len(options))]
            d = max(qubit_depth[q_pair[0]], qubit_depth[q_pair[1]])
            gates.append(('CZ', q_pair, d))
            qubit_depth[q_pair[0]] = d + 1
            qubit_depth[q_pair[1]] = d + 1
    
    return gates


# =============================================================================
# DAG CONSTRUCTION
# =============================================================================

def build_dag(gates, nq, max_nodes=MAX_NODES):
    """
    Build DAG representation:
      - Gate features: one-hot [Start, U3, CZ, End, q0, q1, ..., q_{nq-1}]
        Dimension = 4 + nq
      - Adjacency: directed, padded to max_nodes
    """
    n_total = len(gates) + 2  # +Start, +End
    if n_total > max_nodes:
        raise ValueError(f"Circuit has {n_total} nodes, exceeds max_nodes={max_nodes}")
    
    feat_dim = 4 + nq
    features = np.zeros((max_nodes, feat_dim), dtype=np.float32)
    adj = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    
    # Start node (idx 0): connects to all initial gates
    features[0, GATE_TYPE_IDX['Start']] = 1.0
    # End node (idx -1): receives from all final gates
    end_idx = len(gates) + 1
    features[end_idx, GATE_TYPE_IDX['End']] = 1.0
    
    # Track last gate touching each qubit
    last_gate_on_qubit = [0] * nq  # start with Start node
    
    for g_idx, (gtype, qubits, _) in enumerate(gates):
        node_idx = g_idx + 1  # +1 for Start
        features[node_idx, GATE_TYPE_IDX[gtype]] = 1.0
        for q in qubits:
            features[node_idx, 4 + q] = 1.0
            # Add edge from last gate on this qubit
            adj[last_gate_on_qubit[q], node_idx] = 1.0
            last_gate_on_qubit[q] = node_idx
    
    # Connect last gates to End
    for q in range(nq):
        adj[last_gate_on_qubit[q], end_idx] = 1.0
    
    return features, adj


# =============================================================================
# QUANTUM SIMULATION — Ground truth Q1 and Q2
# =============================================================================

def apply_u3(state, qubit, nq, theta, phi, lam):
    """Apply U3 gate to a specific qubit on the full state vector."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    U = np.array([
        [c, -np.exp(1j * lam) * s],
        [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]
    ], dtype=complex)
    
    # Reshape state to apply U on qubit `qubit`
    shape = [2] * nq
    state = state.reshape(shape)
    state = np.tensordot(U, state, axes=([1], [qubit]))
    # Move axis back
    state = np.moveaxis(state, 0, qubit)
    return state.reshape(-1)


def apply_cz(state, q1, q2, nq):
    """Apply CZ gate on qubits q1, q2."""
    shape = [2] * nq
    state = state.reshape(shape)
    # CZ: flip sign when both qubits are 1
    # Build slicer
    idx = [slice(None)] * nq
    idx[q1] = 1
    idx[q2] = 1
    state[tuple(idx)] *= -1
    return state.reshape(-1)


def simulate_circuit(gates, nq, params):
    """Simulate one circuit with given U3 parameters. Returns state vector."""
    state = np.zeros(2**nq, dtype=complex)
    state[0] = 1.0  # |0...0>
    
    u3_idx = 0
    for gtype, qubits, _ in gates:
        if gtype == 'U3':
            theta, phi, lam = params[u3_idx]
            state = apply_u3(state, qubits[0], nq, theta, phi, lam)
            u3_idx += 1
        else:  # CZ
            state = apply_cz(state, qubits[0], qubits[1], nq)
    
    return state


def reduced_density_matrix(state, nq, subsystem):
    """Compute reduced density matrix on `subsystem` (tuple of qubit indices)."""
    keep = sorted(subsystem)
    trace_out = [q for q in range(nq) if q not in keep]
    
    psi = state.reshape([2] * nq)
    # Move kept axes to front
    new_order = keep + trace_out
    psi = np.transpose(psi, new_order)
    dim_keep = 2 ** len(keep)
    dim_trace = 2 ** len(trace_out)
    psi = psi.reshape(dim_keep, dim_trace)
    rho = psi @ psi.conj().T
    return rho


def compute_q1_q2(state, nq):
    """Compute Q1 (Meyer-Wallach) and Q2 (Scott Order-2) for one state."""
    # Q1: 2 * (1 - (1/n) * sum_i tr(rho_i^2))
    # Note: Brennen form, equivalent to MW
    q1_sum = 0.0
    for i in range(nq):
        rho_i = reduced_density_matrix(state, nq, (i,))
        tr_rho2 = np.real(np.trace(rho_i @ rho_i))
        q1_sum += tr_rho2
    q1 = 2.0 * (1.0 - q1_sum / nq)
    
    # Q2: 4/3 * (1 - 2/(n(n-1)) * sum_{|S|=2} tr(rho_S^2))
    q2_sum = 0.0
    pairs = list(combinations(range(nq), 2))
    for pair in pairs:
        rho_S = reduced_density_matrix(state, nq, pair)
        tr_rho2 = np.real(np.trace(rho_S @ rho_S))
        q2_sum += tr_rho2
    q2 = (4.0 / 3.0) * (1.0 - (2.0 / (nq * (nq - 1))) * q2_sum)
    
    return q1, q2


def ground_truth(gates, nq, n_samples=500):
    """Compute Q1, Q2 averaged over `n_samples` random parameter samples."""
    n_u3 = sum(1 for g, _, _ in gates if g == 'U3')
    
    q1_vals = []
    q2_vals = []
    for _ in range(n_samples):
        params = np.random.uniform(0, 2*np.pi, size=(n_u3, 3))
        state = simulate_circuit(gates, nq, params)
        q1, q2 = compute_q1_q2(state, nq)
        q1_vals.append(q1)
        q2_vals.append(q2)
    
    return np.mean(q1_vals), np.mean(q2_vals)


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_circuits', type=int, default=200,
                        help='Number of 8-qubit circuits to generate')
    parser.add_argument('--sampling_iter', type=int, default=500,
                        help='Parameter samples per circuit for ground truth')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_nodes', type=int, default=MAX_NODES)
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    
    out_base = f"GeneratedCircuits/qubit-{NQ_TARGET}"
    out_q1 = os.path.join(out_base, "Graph_Entanglement")
    out_q2 = os.path.join(out_base, "Graph_Scott2")
    os.makedirs(out_q1, exist_ok=True)
    os.makedirs(out_q2, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"  Generating {args.n_circuits} 8-qubit pilot circuits")
    print(f"  Max nodes: {args.max_nodes}, Sampling iter: {args.sampling_iter}")
    print(f"{'='*70}\n")
    
    graphs = []
    adjs = []
    q1_labels = []
    q2_labels = []
    gate_counts = []
    circuit_depths = []
    
    start_time = time.time()
    
    for i in range(args.n_circuits):
        if i % 20 == 0:
            elapsed = time.time() - start_time
            print(f"  [{i}/{args.n_circuits}] elapsed: {elapsed:.0f}s")
        
        # Retry if circuit exceeds max_nodes
        for _ in range(10):
            gates = generate_circuit(NQ_TARGET)
            if len(gates) + 2 <= args.max_nodes:
                break
        else:
            print(f"  Warning: failed to generate circuit < {args.max_nodes} nodes after 10 tries; skipping")
            continue
        
        feat, adj = build_dag(gates, NQ_TARGET, args.max_nodes)
        q1, q2 = ground_truth(gates, NQ_TARGET, args.sampling_iter)
        
        graphs.append(feat)
        adjs.append(adj)
        # Format: (idx, [], value) — to match paper convention
        q1_labels.append((i, [], q1))
        q2_labels.append((i, [], q2))
        gate_counts.append(len(gates))
        circuit_depths.append(max(d for _, _, d in gates) + 1)
    
    total_time = time.time() - start_time
    
    # Save
    with open(os.path.join(out_q1, 'list_graph.pkl'), 'wb') as f:
        pickle.dump(graphs, f)
    with open(os.path.join(out_q1, 'list_adj.pkl'), 'wb') as f:
        pickle.dump(adjs, f)
    with open(os.path.join(out_q1, 'list_ent.pkl'), 'wb') as f:
        pickle.dump(q1_labels, f)
    
    with open(os.path.join(out_q2, 'list_graph.pkl'), 'wb') as f:
        pickle.dump(graphs, f)
    with open(os.path.join(out_q2, 'list_adj.pkl'), 'wb') as f:
        pickle.dump(adjs, f)
    with open(os.path.join(out_q2, 'list_scott2.pkl'), 'wb') as f:
        pickle.dump(q2_labels, f)
    
    # Stats
    q1_arr = np.array([x[2] for x in q1_labels])
    q2_arr = np.array([x[2] for x in q2_labels])
    
    print(f"\n{'='*70}")
    print(f"  Done! Generated {len(graphs)} circuits in {total_time:.0f}s")
    print(f"{'='*70}")
    print(f"  Gate count: mean={np.mean(gate_counts):.1f}, min={min(gate_counts)}, max={max(gate_counts)}")
    print(f"  Depth:      mean={np.mean(circuit_depths):.1f}, min={min(circuit_depths)}, max={max(circuit_depths)}")
    print(f"  Q1: mean={q1_arr.mean():.4f}, std={q1_arr.std():.4f}, range=[{q1_arr.min():.4f}, {q1_arr.max():.4f}]")
    print(f"  Q2: mean={q2_arr.mean():.4f}, std={q2_arr.std():.4f}, range=[{q2_arr.min():.4f}, {q2_arr.max():.4f}]")
    print(f"\n  Output saved to: {out_base}")


if __name__ == '__main__':
    main()