
import os
import sys
import time
import json
import pickle
import argparse
import random
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_model_transformer import TransformerPredictor


# CONFIG

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "GeneratedCircuits"
OUTPUT_DIR = "a_results_generation"

# Trained model paths (best seed = 0 dari 10-seed audit-aligned training)
MODEL_PATHS = {
    'Q1': lambda q: f"a_Model_Entanglement_Q1/qubit-{q}/a_model_seed0.pth",
    'Q2': lambda q: f"a_Model_Scott2_Q2/qubit-{q}/a_model_seed0.pth",
}

# Gate count ranges per qubit 
GATE_RANGES = {
    4: (10, 29),
    5: (15, 34),
    6: (20, 39),
}

# Max gates 
MAX_GATENUM = 39
MAX_NODES = MAX_GATENUM + 2  # +2 start dan end node


class EvalArgs:
    """Model args untuk inference (no dropout)"""
    hidden_dim = 32
    nhead = 2
    num_layers = 2
    dropout = False
    dropratio = 0.0


# RANDOM PQC GENERATION

def generate_random_pqc(num_qubits, num_gates, rng=None):
    """
    Generate random PQC with U3 + nearest-neighbor CZ gates.
    Format: list of [gate_type, q1, q2]
        gate_type 1 = U3 (q1 only)
        gate_type 2 = CZ (q1, q2 = q1+1 nearest neighbor)
    """
    if rng is None:
        rng = random
    
    circuit = []
    for _ in range(num_gates):
        gate_type = rng.choice([1, 2])
        if gate_type == 1:
            q = rng.randint(0, num_qubits - 1)
            circuit.append([1, q, -1])
        else:
            # Nearest-neighbor CZ
            q1 = rng.randint(0, num_qubits - 2)
            q2 = q1 + 1
            circuit.append([2, q1, q2])
    return circuit

# FAST TOPOLOGICAL PRE-SCREENING (Stage 1 of Algorithm 1)

def compute_topology_fast(circuit, num_qubits):
    """Fast computation hanya R_CZ dan D (untuk pre-screening)"""
    n_total = len(circuit)
    if n_total == 0:
        return None
    
    n_cz = 0
    edges = set()
    for op in circuit:
        if op[0] == 2:
            n_cz += 1
            q1, q2 = int(op[1]), int(op[2])
            if q1 < num_qubits and q2 < num_qubits:
                edges.add(tuple(sorted([q1, q2])))
    
    R_CZ = n_cz / n_total
    D = 2 * len(edges) / (num_qubits * (num_qubits - 1)) if num_qubits > 1 else 0.0
    
    return {'R_CZ': R_CZ, 'D': D, 'N_total': n_total, 'N_CZ': n_cz}

# DAG ENCODING

def encode_circuit_to_dag(circuit, num_qubits, max_qubits=6):

    feature_dim = 4 + max_qubits
    graph_features = np.zeros((MAX_NODES, feature_dim), dtype=np.float32)
    adj_matrix = np.zeros((MAX_NODES, MAX_NODES), dtype=np.float32)
    
    # Start node
    graph_features[0, 0] = 1.0
    
    # Process each gate
    n_gates_used = min(len(circuit), MAX_GATENUM)
    for i in range(n_gates_used):
        node_idx = i + 1
        op = circuit[i]
        gate_type = int(op[0])
        
        if gate_type == 1:  # U3
            graph_features[node_idx, 1] = 1.0
            q1 = int(op[1])
            if 0 <= q1 < max_qubits:
                graph_features[node_idx, 4 + q1] = 1.0
        elif gate_type == 2:  # CZ
            graph_features[node_idx, 2] = 1.0
            q1, q2 = int(op[1]), int(op[2])
            if 0 <= q1 < max_qubits:
                graph_features[node_idx, 4 + q1] = 1.0
            if 0 <= q2 < max_qubits:
                graph_features[node_idx, 4 + q2] = 1.0
    
    # End node
    end_idx = n_gates_used + 1
    graph_features[end_idx, 3] = 1.0
    
    # Sequential adjacency
    for i in range(end_idx):
        adj_matrix[i, i + 1] = 1.0
    
    return graph_features, adj_matrix

class ModelManager:
    
    def __init__(self, num_qubits):
        self.num_qubits = num_qubits
        self.qubit_label = str(num_qubits) if num_qubits != 'Mix' else 'Mix'
        self.models = {}
        self._load_models()
    
    def _load_models(self):
        for metric in ['Q1', 'Q2']:
            model_path = MODEL_PATHS[metric](self.qubit_label)
            if not os.path.exists(model_path):
                print(f"  Model {metric} tidak ditemukan: {model_path}")
                continue
            
            model = TransformerPredictor(EvalArgs()).to(DEVICE)
            model.load_state_dict(torch.load(
                model_path, map_location=DEVICE, weights_only=True))
            model.eval()
            self.models[metric] = model
            print(f"   Loaded {metric} model from {model_path}")
    
    def predict(self, graph_features, adj_matrix, metrics_needed):
        ops = torch.tensor(graph_features, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        adj = torch.tensor(adj_matrix, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        
        results = {}
        with torch.no_grad():
            for metric in metrics_needed:
                if metric in self.models:
                    pred = self.models[metric](ops, adj).cpu().numpy()[0]
                    results[metric] = float(pred)
        return results

def get_topology_ranges_from_targets(target_metrics, signatures_data,
                                      relaxation_factor=2.0):

    if signatures_data is None:
        # Fallback: tidak ada constraint
        return {'R_CZ': (0.0, 1.0), 'D': (0.0, 1.0)}
    
    bounds = signatures_data['bounds']
    signatures = signatures_data['signatures']
    
    target_q1 = target_metrics.get('Q1', None)
    target_q2 = target_metrics.get('Q2', None)
    
    # Determine x_bin and y_bin
    def determine_bin(target_val, axis_bounds):
        if target_val is None:
            return None  # all bins
        if target_val < axis_bounds[1]:
            return 0
        elif target_val < axis_bounds[2]:
            return 1
        else:
            return 2
    
    x_bin = determine_bin(target_q1, bounds['x'])  # Q1 axis
    y_bin = determine_bin(target_q2, bounds['y'])  # Q2 axis
    
    # Collect relevant squares
    relevant_squares = []
    for sq_id in range(9):
        sq_x = sq_id % 3
        sq_y = sq_id // 3
        if x_bin is not None and sq_x != x_bin:
            continue
        if y_bin is not None and sq_y != y_bin:
            continue
        relevant_squares.append(sq_id)
    
    # Collect (R_CZ, D) ranges from relevant squares
    R_CZ_ranges = []
    D_ranges = []
    
    for sq_id in relevant_squares:
        sig = signatures.get(f'square_{sq_id}')
        if sig is None or sig['count'] < 5:
            continue
        
        # Range: mean ± relaxation_factor * std
        r_cz_lo = max(0.0, sig['R_CZ_mean'] - relaxation_factor * sig['R_CZ_std'])
        r_cz_hi = min(1.0, sig['R_CZ_mean'] + relaxation_factor * sig['R_CZ_std'])
        d_lo = max(0.0, sig['D_mean'] - relaxation_factor * sig['D_std'])
        d_hi = min(1.0, sig['D_mean'] + relaxation_factor * sig['D_std'])
        
        R_CZ_ranges.append((r_cz_lo, r_cz_hi))
        D_ranges.append((d_lo, d_hi))
    
    if not R_CZ_ranges:
        # No relevant squares found → no constraint
        return {'R_CZ': (0.0, 1.0), 'D': (0.0, 1.0)}
    
    # Union of all relevant ranges (union karena multiple squares allowed)
    r_cz_lo_final = min(r[0] for r in R_CZ_ranges)
    r_cz_hi_final = max(r[1] for r in R_CZ_ranges)
    d_lo_final = min(r[0] for r in D_ranges)
    d_hi_final = max(r[1] for r in D_ranges)
    
    return {
        'R_CZ': (r_cz_lo_final, r_cz_hi_final),
        'D': (d_lo_final, d_hi_final),
    }


def generate_pqc(num_qubits,
                 target_q1=None, target_q2=None,
                 q1_range=None, q2_range=None,
                 tolerance=0.05,
                 max_attempts=10000,
                 model_manager=None,
                 signatures_data=None,
                 relaxation_factor=2.0,
                 verbose=True,
                 rng=None):

    if rng is None:
        rng = random.Random()
    
    # Build target ranges
    target_ranges = {}
    target_metrics = {}
    
    if target_q1 is not None:
        target_ranges['Q1'] = (target_q1 - tolerance, target_q1 + tolerance)
        target_metrics['Q1'] = target_q1
    elif q1_range is not None:
        target_ranges['Q1'] = q1_range
        target_metrics['Q1'] = (q1_range[0] + q1_range[1]) / 2
    
    if target_q2 is not None:
        target_ranges['Q2'] = (target_q2 - tolerance, target_q2 + tolerance)
        target_metrics['Q2'] = target_q2
    elif q2_range is not None:
        target_ranges['Q2'] = q2_range
        target_metrics['Q2'] = (q2_range[0] + q2_range[1]) / 2
    
    if not target_ranges:
        raise ValueError("Tidak ada target di-specify!")
    
    metrics_needed = list(target_ranges.keys())
    
    if verbose:
        print(f"\n Target metrics:")
        for m, r in target_ranges.items():
            print(f"   {m}: [{r[0]:.3f}, {r[1]:.3f}]")
    
    # Stage 0: Derive topology pre-screening ranges
    topo_ranges = get_topology_ranges_from_targets(
        target_metrics, signatures_data, relaxation_factor)
    
    if verbose:
        print(f"\n Pre-screening topology ranges:")
        print(f"   R_CZ: [{topo_ranges['R_CZ'][0]:.3f}, {topo_ranges['R_CZ'][1]:.3f}]")
        print(f"   D:    [{topo_ranges['D'][0]:.3f}, {topo_ranges['D'][1]:.3f}]")
    
    # Search loop (Algorithm 1)
    gate_min, gate_max = GATE_RANGES.get(num_qubits, (15, 35))
    
    t_start = time.time()
    n_attempts = 0
    n_passed_topology = 0
    n_topology_time = 0.0
    n_transformer_time = 0.0
    
    while n_attempts < max_attempts:
        n_attempts += 1
        
        # Generate random PQC
        num_gates = rng.randint(gate_min, gate_max)
        circuit = generate_random_pqc(num_qubits, num_gates, rng)
        
        # Stage 1: Topology pre-screening (FAST)
        t0 = time.time()
        topo = compute_topology_fast(circuit, num_qubits)
        n_topology_time += time.time() - t0
        
        if topo is None:
            continue
        
        if not (topo_ranges['R_CZ'][0] <= topo['R_CZ'] <= topo_ranges['R_CZ'][1]):
            continue
        if not (topo_ranges['D'][0] <= topo['D'] <= topo_ranges['D'][1]):
            continue
        
        n_passed_topology += 1
        
        # Stage 2: Transformer prediction (precise)
        t0 = time.time()
        graph_features, adj_matrix = encode_circuit_to_dag(circuit, num_qubits)
        predictions = model_manager.predict(graph_features, adj_matrix, metrics_needed)
        n_transformer_time += time.time() - t0
        
        # Check all target conditions
        all_match = True
        for m, (lo, hi) in target_ranges.items():
            if m not in predictions:
                all_match = False
                break
            if not (lo <= predictions[m] <= hi):
                all_match = False
                break
        
        if all_match:
            elapsed = time.time() - t_start
            if verbose:
                print(f"\n FOUND PQC!")
                print(f"   Total attempts: {n_attempts}")
                print(f"   Pre-screening pass rate: {n_passed_topology}/{n_attempts} "
                      f"({100*n_passed_topology/n_attempts:.1f}%)")
                print(f"   Total time: {elapsed:.3f}s")
                print(f"     - Topology screening: {n_topology_time:.3f}s")
                print(f"     - Transformer prediction: {n_transformer_time:.3f}s")
                print(f"   Predicted values:")
                for m, v in predictions.items():
                    target = target_metrics.get(m, "N/A")
                    print(f"     {m}: {v:.4f} (target: {target})")
            
            return {
                'circuit': circuit,
                'topology': topo,
                'predicted_metrics': predictions,
                'target_ranges': target_ranges,
                'target_metrics': target_metrics,
                'search_count': n_attempts,
                'passed_topology': n_passed_topology,
                'time_seconds': elapsed,
                'time_topology': n_topology_time,
                'time_transformer': n_transformer_time,
                'num_qubits': num_qubits,
                'num_gates': len(circuit),
            }
    
    elapsed = time.time() - t_start
    if verbose:
        print(f"\n FAILED after {max_attempts} attempts ({elapsed:.1f}s)")
        print(f"   Pre-screening pass rate: {n_passed_topology}/{n_attempts} "
              f"({100*n_passed_topology/n_attempts:.1f}%)")
        print(f"   Suggestion: increase tolerance, max_attempts, atau relaxation_factor")
    return None


def load_signatures(num_qubits):
    """Load topological signatures untuk num_qubits"""
    sig_path = f"{OUTPUT_DIR}/qubit-{num_qubits}/a_topological_signatures_q1q2.json"
    if not os.path.exists(sig_path):
        print(f"⚠️ Signatures tidak ada untuk qubit-{num_qubits}: {sig_path}")
        print(f"   Run: python a_paper_topological_analysis.py --qubit {num_qubits}")
        return None
    
    with open(sig_path, 'r') as f:
        data = json.load(f)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_qubits", type=int, required=True, choices=[4, 5, 6])
    parser.add_argument("--target_q1", type=float, default=None,
                        help="Target Q1 value (Meyer-Wallach)")
    parser.add_argument("--target_q2", type=float, default=None,
                        help="Target Q2 value (Scott Order-2)")
    parser.add_argument("--tolerance", type=float, default=0.05,
                        help="Tolerance band (target ± tolerance)")
    parser.add_argument("--max_attempts", type=int, default=10000)
    parser.add_argument("--relaxation_factor", type=float, default=2.0,
                        help="Pre-screening looseness (higher = more permissive)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    # Validate input
    if args.target_q1 is None and args.target_q2 is None:
        print(" Tidak ada target di-specify. Gunakan --target_q1 dan/atau --target_q2.")
        print("\nExamples:")
        print("  python a_paper_pqc_generator.py --num_qubits 6 --target_q1 0.5")
        print("  python a_paper_pqc_generator.py --num_qubits 6 --target_q2 0.4")
        print("  python a_paper_pqc_generator.py --num_qubits 6 --target_q1 0.5 --target_q2 0.4")
        return
    
    # Determine target type
    has_q1 = args.target_q1 is not None
    has_q2 = args.target_q2 is not None
    if has_q1 and has_q2:
        target_type = "PAIR (Q1 + Q2)"
    elif has_q1:
        target_type = "SINGLE Q1"
    else:
        target_type = "SINGLE Q2"
    
    print(f"\n{'='*70}")
    print(f" PQC GENERATOR — Algorithm 1 (Zhang adapted)")
    print(f"{'='*70}")
    print(f"   Target type: {target_type}")
    print(f"   Qubits: {args.num_qubits}")
    print(f"   Tolerance: {args.tolerance}")
    print(f"   Max attempts: {args.max_attempts}")
    
    # Setup random seed
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    
    # Load model
    print(f"\n Loading models for qubit-{args.num_qubits}...")
    model_manager = ModelManager(args.num_qubits)
    
    if has_q1 and 'Q1' not in model_manager.models:
        print(" Q1 model tidak tersedia, abort.")
        return
    if has_q2 and 'Q2' not in model_manager.models:
        print(" Q2 model tidak tersedia, abort.")
        return
    
    # Load signatures
    signatures_data = load_signatures(args.num_qubits)
    
    # Run generator
    result = generate_pqc(
        num_qubits=args.num_qubits,
        target_q1=args.target_q1,
        target_q2=args.target_q2,
        tolerance=args.tolerance,
        max_attempts=args.max_attempts,
        model_manager=model_manager,
        signatures_data=signatures_data,
        relaxation_factor=args.relaxation_factor,
        rng=rng,
    )
    
    if result:
        print(f"\n GENERATED PQC SUMMARY:")
        print(f"   Number of gates: {len(result['circuit'])}")
        print(f"   Topology: R_CZ={result['topology']['R_CZ']:.3f}, "
              f"D={result['topology']['D']:.3f}")
        
        # Save result
        save_dir = f"{OUTPUT_DIR}/qubit-{args.num_qubits}"
        os.makedirs(save_dir, exist_ok=True)
        
        suffix = []
        if has_q1: suffix.append(f"q1_{args.target_q1:.2f}")
        if has_q2: suffix.append(f"q2_{args.target_q2:.2f}")
        suffix_str = "_".join(suffix)
        
        save_path = f"{save_dir}/a_generated_pqc_{suffix_str}.pkl"
        with open(save_path, 'wb') as f:
            pickle.dump(result, f)
        print(f"\n✅ Saved: {save_path}")


if __name__ == '__main__':
    main()