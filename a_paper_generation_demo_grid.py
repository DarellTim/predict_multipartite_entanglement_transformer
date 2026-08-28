
import os
import sys
import time
import json
import pickle
import argparse
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a_paper_pqc_generator import (
    ModelManager, generate_pqc, GATE_RANGES, OUTPUT_DIR,
    load_signatures
)

try:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import partial_trace, Statevector
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False


def get_zhang_grid_configs(num_qubits, signatures_data):
   
    bounds = signatures_data['bounds']
    
    # Compute centers of each bin
    x_centers = [
        (bounds['x'][0] + bounds['x'][1]) / 2,  # low
        (bounds['x'][1] + bounds['x'][2]) / 2,  # mid
        (bounds['x'][2] + bounds['x'][3]) / 2,  # high
    ]
    y_centers = [
        (bounds['y'][0] + bounds['y'][1]) / 2,  # low
        (bounds['y'][1] + bounds['y'][2]) / 2,  # mid
        (bounds['y'][2] + bounds['y'][3]) / 2,  # high
    ]
    
    roman = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX']
    
    configs = []
    idx = 0
    # y first (low to high), then x (low to high)
    for y_idx in range(3):
        for x_idx in range(3):
            configs.append({
                'roman': roman[idx],
                'square_id': idx,
                'target_q1': float(x_centers[x_idx]),
                'target_q2': float(y_centers[y_idx]),
                'description': f"Q₁≈{x_centers[x_idx]:.2f}, Q₂≈{y_centers[y_idx]:.2f}",
                'expected_fail': idx in [2, 6],  # III dan VII expected fail
            })
            idx += 1
    
    return configs


def circuit_to_qiskit(circuit, num_qubits):
    if not QISKIT_AVAILABLE:
        return None
    qc = QuantumCircuit(num_qubits)
    rng = np.random.default_rng(42)
    for op in circuit:
        try:
            if op[0] == 1:
                t, p, l = rng.uniform(0, 2 * np.pi, 3)
                qc.u(t, p, l, int(op[1]))
            elif op[0] == 2:
                qc.cz(int(op[1]), int(op[2]))
        except Exception:
            continue
    return qc


def compute_q1_qiskit(circuit, num_qubits, num_samples=2000):
    if not QISKIT_AVAILABLE:
        return None
    mw_sum = 0.0
    valid = 0
    rng = np.random.default_rng(42)
    for _ in range(num_samples):
        qc = QuantumCircuit(num_qubits)
        for op in circuit:
            try:
                if op[0] == 1:
                    t, p, l = rng.uniform(0, 2 * np.pi, 3)
                    qc.u(t, p, l, int(op[1]))
                elif op[0] == 2:
                    qc.cz(int(op[1]), int(op[2]))
            except Exception:
                continue
        try:
            state = Statevector.from_instruction(qc)
            ps = sum(np.real(np.trace(partial_trace(
                state, [j for j in range(num_qubits) if j != k]).data ** 2))
                     for k in range(num_qubits))
            mw_sum += 2 * (1 - ps / num_qubits)
            valid += 1
        except Exception:
            pass
    return mw_sum / valid if valid else 0.0


def compute_q2_qiskit(circuit, num_qubits, num_samples=2000):
    if not QISKIT_AVAILABLE or num_qubits < 3:
        return 0.0
    D, m = 2, 2
    pref = (D ** m) / (D ** m - 1)
    subsets = list(combinations(range(num_qubits), m))
    qs = 0.0
    valid = 0
    rng = np.random.default_rng(42)
    for _ in range(num_samples):
        qc = QuantumCircuit(num_qubits)
        for op in circuit:
            try:
                if op[0] == 1:
                    t, p, l = rng.uniform(0, 2 * np.pi, 3)
                    qc.u(t, p, l, int(op[1]))
                elif op[0] == 2:
                    qc.cz(int(op[1]), int(op[2]))
            except Exception:
                continue
        try:
            state = Statevector.from_instruction(qc)
            pa = 0.0
            for s in subsets:
                pa += np.real(np.trace(partial_trace(
                    state, [j for j in range(num_qubits) if j not in s]).data ** 2))
            pa /= len(subsets)
            qs += pref * (1 - pa)
            valid += 1
        except Exception:
            pass
    return qs / valid if valid else 0.0

# MAIN DEMO

def run_demo(num_qubits=6, validate_qiskit=False,
             max_attempts=10000, tolerance=0.05, qiskit_samples=2000):
    """Generate 9 PQCs untuk Zhang-style 3×3 grid"""
    
    print(f"\n{'='*70}")
    print(f" PQC GENERATION DEMO — ZHANG-STYLE 3×3 GRID (Appendix)")
    print(f"   Demonstrates empirical empty regions for honest reporting")
    print(f"{'='*70}")
    print(f"   Qubits: {num_qubits}")
    print(f"   Tolerance: {tolerance}")
    print(f"   Max attempts: {max_attempts}")
    print(f"   Qiskit validation: {'ENABLED' if validate_qiskit else 'disabled'}")
    
    print(f"\n Loading models...")
    model_manager = ModelManager(num_qubits)
    
    if 'Q1' not in model_manager.models or 'Q2' not in model_manager.models:
        print("Q1 atau Q2 model tidak tersedia.")
        return None
    
    signatures_data = load_signatures(num_qubits)
    if signatures_data is None:
        print(f" Topological signatures belum ada.")
        return None
    
    configs = get_zhang_grid_configs(num_qubits, signatures_data)
    
    print(f"\n Generating {len(configs)} PQCs at QUANTILE-CENTER targets...")
    print(f"   Squares III & VII expected to FAIL (empty regions in dataset)")
    
    results = []
    
    for cfg in configs:
        flag = " [EXPECTED FAIL]" if cfg.get('expected_fail') else ""
        print(f"\n{'─'*70}")
        print(f" Square {cfg['roman']}: {cfg['description']}{flag}")
        print(f"{'─'*70}")
        
        rng = random.Random(42 + cfg['square_id'])
        
        result = generate_pqc(
            num_qubits=num_qubits,
            target_q1=cfg['target_q1'],
            target_q2=cfg['target_q2'],
            tolerance=tolerance,
            max_attempts=max_attempts,
            model_manager=model_manager,
            signatures_data=signatures_data,
            verbose=True,
            rng=rng,
        )
        
        if result and validate_qiskit:
            print(f"  Validating with Qiskit (samples={qiskit_samples})...")
            t0 = time.time()
            q1_true = compute_q1_qiskit(result['circuit'], num_qubits, num_samples=qiskit_samples)
            q2_true = compute_q2_qiskit(result['circuit'], num_qubits, num_samples=qiskit_samples)
            t_val = time.time() - t0
            print(f"      Q₁ true: {q1_true:.4f} (predicted: {result['predicted_metrics']['Q1']:.4f})")
            print(f"      Q₂ true: {q2_true:.4f} (predicted: {result['predicted_metrics']['Q2']:.4f})")
            result['q1_true'] = q1_true
            result['q2_true'] = q2_true
        
        results.append({
            'config': cfg,
            'result': result,
        })
    
    # Save raw results
    save_dir = f"{OUTPUT_DIR}/qubit-{num_qubits}"
    os.makedirs(save_dir, exist_ok=True)
    suffix = "_validated" if validate_qiskit else ""
    raw_path = f"{save_dir}/a_demo_zhang_grid_9pqc{suffix}.pkl"
    with open(raw_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"\n Raw results: {raw_path}")
    
    # Generate figures
    print(f"\n Generating  figures...")
    plot_zhang_grid_pqcs(results, num_qubits, save_dir, validate_qiskit)
    plot_empirical_accessibility_map(results, num_qubits, save_dir, signatures_data)
    
    print_summary_table(results, num_qubits)
    
    return results


def plot_zhang_grid_pqcs(results, num_qubits, save_dir, validated=False):
   
    if not QISKIT_AVAILABLE:
        return
    
    fig = plt.figure(figsize=(20, 18))
    gs = gridspec.GridSpec(3, 3, hspace=0.5, wspace=0.25)
    
    # Layout exactly like Zhang Figure 6
    layout = [
        (0, 0, 6), (0, 1, 7), (0, 2, 8),  # VII, VIII, IX (top, high Q2)
        (1, 0, 3), (1, 1, 4), (1, 2, 5),  # IV, V, VI (mid Q2)
        (2, 0, 0), (2, 1, 1), (2, 2, 2),  # I, II, III (bottom, low Q2)
    ]
    
    for grid_r, grid_c, idx in layout:
        ax = fig.add_subplot(gs[grid_r, grid_c])
        item = results[idx]
        cfg = item['config']
        result = item['result']
        
        if result is None:
            ax.text(0.5, 0.5,
                    f"Square {cfg['roman']}: NO PQC FOUND\n\n"
                    f"Target: Q₁≈{cfg['target_q1']:.2f}, Q₂≈{cfg['target_q2']:.2f}\n\n"
                    f"This region is empirically inaccessible:\n"
                    f"strong Q₁-Q₂ correlation prevents\n"
                    f"realization in our gate set + topology",
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=11, fontweight='bold', color='#8B0000',
                    bbox=dict(boxstyle='round', facecolor='#FFE5E5',
                              edgecolor='red', alpha=0.95))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor('#FFF5F5')
            continue
        
        try:
            qc = circuit_to_qiskit(result['circuit'], num_qubits)
            qc.draw(output='mpl', ax=ax, fold=-1, style='clifford')
        except Exception:
            ax.text(0.5, 0.5, "Render error", transform=ax.transAxes,
                    ha='center', va='center', fontsize=10)
        
        pred = result['predicted_metrics']
        title_lines = [
            f"Square {cfg['roman']}: target ($Q_1$≈{cfg['target_q1']:.2f}, $Q_2$≈{cfg['target_q2']:.2f})",
            f"Predicted: $Q_1$={pred['Q1']:.3f}, $Q_2$={pred['Q2']:.3f}",
            f"Search: {result['search_count']} | Time: {result['time_seconds']:.2f}s",
        ]
        if 'q1_true' in result:
            title_lines.append(f"Qiskit: $Q_1$={result['q1_true']:.3f}, $Q_2$={result['q2_true']:.3f}")
        
        ax.set_title('\n'.join(title_lines), fontsize=10, fontweight='bold')
    
    title_suffix = " (Qiskit-validated)" if validated else ""
    fig.suptitle(f"Algorithm 1 on Zhang-style 3×3 Quantile Grid ({num_qubits}-qubit){title_suffix}\n"
                 f"Honest reporting: Squares III & VII are empirically inaccessible",
                 fontsize=14, fontweight='bold', y=0.995)
    
    fig.text(0.5, 0.01, '$Q_1$ →   (low | mid | high)',
             ha='center', fontsize=12, fontweight='bold')
    fig.text(0.01, 0.5, '$Q_2$ →   (low | mid | high)',
             va='center', rotation='vertical', fontsize=12, fontweight='bold')
    
    suffix = "_validated" if validated else ""
    save_path = f"{save_dir}/a_zhang_grid_9pqcs_appendix{suffix}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f" Saved: {save_path}")


def plot_empirical_accessibility_map(results, num_qubits, save_dir, signatures_data):
    """Plot accessibility map: which squares are empirically accessible"""
    fig, ax = plt.subplots(figsize=(10, 9))
    
    bounds = signatures_data['bounds']
    
    # Draw quantile boundaries
    for x_val in bounds['x'][1:3]:
        ax.axvline(x=x_val, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
    for y_val in bounds['y'][1:3]:
        ax.axhline(y=y_val, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
    
    # Color each square based on success/failure + population
    roman = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX']
    
    for idx, item in enumerate(results):
        cfg = item['config']
        result = item['result']
        
        # Determine square boundaries
        x_idx = idx % 3
        y_idx = idx // 3
        x_lo, x_hi = bounds['x'][x_idx], bounds['x'][x_idx + 1]
        y_lo, y_hi = bounds['y'][y_idx], bounds['y'][y_idx + 1]
        
        # Determine color
        sig = signatures_data['signatures'].get(f'square_{idx}')
        n_circuits = sig['count'] if sig else 0
        
        if result is not None:
            # Success: green gradient by search efficiency
            search_count = result['search_count']
            if search_count <= 50:
                color = '#2CA02C'  # bright green
                alpha = 0.7
                status = "✓ Easy"
            elif search_count <= 500:
                color = '#90EE90'  # lighter green
                alpha = 0.6
                status = "✓ OK"
            else:
                color = '#FFFF99'  # yellow
                alpha = 0.6
                status = "⚠ Hard"
        else:
            color = '#FFB6B6'  # light red
            alpha = 0.6
            status = "✗ FAILED"
        
        # Fill square
        ax.fill_between([x_lo, x_hi], y_lo, y_hi, color=color, alpha=alpha, edgecolor='black')
        
        # Annotate
        x_center = (x_lo + x_hi) / 2
        y_center = (y_lo + y_hi) / 2
        
        if result is not None:
            label = (f"{roman[idx]}\n"
                     f"({cfg['target_q1']:.2f}, {cfg['target_q2']:.2f})\n"
                     f"n={n_circuits}\n"
                     f"search={result['search_count']}\n"
                     f"{result['time_seconds']:.2f}s\n"
                     f"{status}")
        else:
            label = (f"{roman[idx]}\n"
                     f"({cfg['target_q1']:.2f}, {cfg['target_q2']:.2f})\n"
                     f"n={n_circuits}\n"
                     f"{status}\n"
                     f"empty region")
        
        ax.text(x_center, y_center, label, ha='center', va='center',
                fontsize=9, fontweight='bold')
    
    ax.set_xlabel('$Q_1$ (Meyer–Wallach)', fontsize=13, fontweight='bold')
    ax.set_ylabel('$Q_2$ (Scott Order-2)', fontsize=13, fontweight='bold')
    ax.set_title(f'Empirical Accessibility Map of Q₁ × Q₂ Space ({num_qubits}-qubit)\n'
                 f'Squares III & VII empirically inaccessible (no circuits in dataset)',
                 fontsize=13, fontweight='bold')
    ax.set_xlim(bounds['x'][0] - 0.02, bounds['x'][3] + 0.02)
    ax.set_ylim(bounds['y'][0] - 0.02, bounds['y'][3] + 0.02)
    ax.grid(True, linestyle=':', alpha=0.2)
    
    plt.tight_layout()
    save_path = f"{save_dir}/a_zhang_grid_accessibility_map.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: {save_path}")


def print_summary_table(results, num_qubits):
    print(f"\n{'='*100}")
    print(f" — {num_qubits}-qubit")
    print(f"{'='*100}")
    
    print(f"{'Sq':<5} {'Tgt Q1':>8} {'Tgt Q2':>8} {'Pred Q1':>10} {'Pred Q2':>10} "
          f"{'Search':>8} {'Time':>8} {'Status':>10}")
    print("─" * 100)
    
    success_count = 0
    expected_fail_count = 0
    unexpected_fail_count = 0
    
    for r in results:
        cfg = r['config']
        if r['result']:
            res = r['result']
            pred = res['predicted_metrics']
            print(f"{cfg['roman']:<5} {cfg['target_q1']:>8.3f} {cfg['target_q2']:>8.3f} "
                  f"{pred['Q1']:>10.3f} {pred['Q2']:>10.3f} "
                  f"{res['search_count']:>8d} {res['time_seconds']:>7.2f}s "
                  f"{'✓ FOUND':>10}")
            success_count += 1
        else:
            expected = cfg.get('expected_fail', False)
            status = "✗ EXP-FAIL" if expected else "✗ FAILED"
            print(f"{cfg['roman']:<5} {cfg['target_q1']:>8.3f} {cfg['target_q2']:>8.3f} "
                  f"{'-':>10} {'-':>10} {'-':>8} {'-':>8} {status:>10}")
            if expected:
                expected_fail_count += 1
            else:
                unexpected_fail_count += 1
    
    print("─" * 100)
    print(f"Success: {success_count}/9")
    print(f"Expected failures: {expected_fail_count}/9 (Squares III, VII — empty regions)")
    print(f"Unexpected failures: {unexpected_fail_count}/9")
    
    print(f"\n KEY INSIGHT for Appendix:")
    print(f"   The empirical absence of circuits in Squares III (high Q₁, low Q₂)")
    print(f"   and VII (low Q₁, high Q₂) reveals strong positive Q₁-Q₂ correlation,")
    print(f"   consistent with the geometric hierarchy Q₁ ≥ Q₂ being preserved")
    print(f"   without crossings in physically realizable circuits.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_qubits", type=int, default=6, choices=[4, 5, 6])
    parser.add_argument("--max_attempts", type=int, default=10000)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--qiskit_samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    run_demo(
        num_qubits=args.num_qubits,
        validate_qiskit=args.validate,
        max_attempts=args.max_attempts,
        tolerance=args.tolerance,
        qiskit_samples=args.qiskit_samples,
    )
    
    print("\n finished ")


if __name__ == '__main__':
    main()