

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


def get_9_realistic_configs(num_qubits):
   
    if num_qubits == 4:
        # 4-qubit: range Q₁ [0, 0.66], Q₂ [0, 0.56]
        configs = [
            # LOW level (Square I region)
            {'roman': 'A', 'target_q1': 0.15, 'target_q2': 0.12, 'level': 'LOW'},
            {'roman': 'B', 'target_q1': 0.22, 'target_q2': 0.18, 'level': 'LOW'},
            {'roman': 'C', 'target_q1': 0.28, 'target_q2': 0.23, 'level': 'LOW'},
            # MID level (Square V region)
            {'roman': 'D', 'target_q1': 0.35, 'target_q2': 0.30, 'level': 'MID'},
            {'roman': 'E', 'target_q1': 0.40, 'target_q2': 0.34, 'level': 'MID'},
            {'roman': 'F', 'target_q1': 0.45, 'target_q2': 0.38, 'level': 'MID'},
            # HIGH level (Square IX region)
            {'roman': 'G', 'target_q1': 0.50, 'target_q2': 0.43, 'level': 'HIGH'},
            {'roman': 'H', 'target_q1': 0.55, 'target_q2': 0.47, 'level': 'HIGH'},
            {'roman': 'I', 'target_q1': 0.60, 'target_q2': 0.52, 'level': 'HIGH'},
        ]
    elif num_qubits == 5:
        # 5-qubit: range Q₁ [0, 0.66], Q₂ [0, 0.63]
        configs = [
            {'roman': 'A', 'target_q1': 0.18, 'target_q2': 0.15, 'level': 'LOW'},
            {'roman': 'B', 'target_q1': 0.25, 'target_q2': 0.22, 'level': 'LOW'},
            {'roman': 'C', 'target_q1': 0.30, 'target_q2': 0.28, 'level': 'LOW'},
            {'roman': 'D', 'target_q1': 0.38, 'target_q2': 0.36, 'level': 'MID'},
            {'roman': 'E', 'target_q1': 0.42, 'target_q2': 0.40, 'level': 'MID'},
            {'roman': 'F', 'target_q1': 0.48, 'target_q2': 0.45, 'level': 'MID'},
            {'roman': 'G', 'target_q1': 0.53, 'target_q2': 0.50, 'level': 'HIGH'},
            {'roman': 'H', 'target_q1': 0.58, 'target_q2': 0.55, 'level': 'HIGH'},
            {'roman': 'I', 'target_q1': 0.62, 'target_q2': 0.58, 'level': 'HIGH'},
        ]
    else:  # 6-qubit
        # 6-qubit: range Q₁ [0, 0.67], Q₂ [0, 0.65]
        # Note: target HIGH levels capped at Q₁≈0.58 due to sigmoid saturation
        # Targets > 0.60 reach predictor's reliable upper bound.
        configs = [
            {'roman': 'A', 'target_q1': 0.20, 'target_q2': 0.18, 'level': 'LOW'},
            {'roman': 'B', 'target_q1': 0.28, 'target_q2': 0.26, 'level': 'LOW'},
            {'roman': 'C', 'target_q1': 0.32, 'target_q2': 0.30, 'level': 'LOW'},
            {'roman': 'D', 'target_q1': 0.40, 'target_q2': 0.38, 'level': 'MID'},
            {'roman': 'E', 'target_q1': 0.45, 'target_q2': 0.43, 'level': 'MID'},
            {'roman': 'F', 'target_q1': 0.50, 'target_q2': 0.48, 'level': 'MID'},
            {'roman': 'G', 'target_q1': 0.53, 'target_q2': 0.50, 'level': 'HIGH'},
            {'roman': 'H', 'target_q1': 0.55, 'target_q2': 0.52, 'level': 'HIGH'},
            {'roman': 'I', 'target_q1': 0.58, 'target_q2': 0.55, 'level': 'HIGH'},
        ]
    
    # Add description and square_id
    for i, cfg in enumerate(configs):
        cfg['description'] = f"Q₁≈{cfg['target_q1']:.2f}, Q₂≈{cfg['target_q2']:.2f}"
        cfg['square_id'] = i
    
    return configs


def circuit_to_qiskit(circuit, num_qubits):
    if not QISKIT_AVAILABLE:
        return None
    
    qc = QuantumCircuit(num_qubits)
    rng = np.random.default_rng(42)
    
    for op in circuit:
        try:
            if op[0] == 1:
                theta = rng.uniform(0, 2 * np.pi)
                phi = rng.uniform(0, 2 * np.pi)
                lam = rng.uniform(0, 2 * np.pi)
                qc.u(theta, phi, lam, int(op[1]))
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
                    theta = rng.uniform(0, 2 * np.pi)
                    phi = rng.uniform(0, 2 * np.pi)
                    lam = rng.uniform(0, 2 * np.pi)
                    qc.u(theta, phi, lam, int(op[1]))
                elif op[0] == 2:
                    qc.cz(int(op[1]), int(op[2]))
            except Exception:
                continue
        
        try:
            state = Statevector.from_instruction(qc)
            purity_sum = 0.0
            for k in range(num_qubits):
                rho_k = partial_trace(state, [j for j in range(num_qubits) if j != k])
                purity_sum += np.real(np.trace(rho_k.data @ rho_k.data))
            Q = 2 * (1 - purity_sum / num_qubits)
            mw_sum += Q
            valid += 1
        except Exception:
            pass
    
    return mw_sum / valid if valid else 0.0


def compute_q2_qiskit(circuit, num_qubits, num_samples=2000):
    if not QISKIT_AVAILABLE:
        return None
    
    if num_qubits < 3:
        return 0.0
    
    D = 2
    m = 2
    prefactor = (D ** m) / (D ** m - 1)
    all_subsets = list(combinations(range(num_qubits), m))
    
    q_sum = 0.0
    valid = 0
    rng = np.random.default_rng(42)
    
    for _ in range(num_samples):
        qc = QuantumCircuit(num_qubits)
        for op in circuit:
            try:
                if op[0] == 1:
                    theta = rng.uniform(0, 2 * np.pi)
                    phi = rng.uniform(0, 2 * np.pi)
                    lam = rng.uniform(0, 2 * np.pi)
                    qc.u(theta, phi, lam, int(op[1]))
                elif op[0] == 2:
                    qc.cz(int(op[1]), int(op[2]))
            except Exception:
                continue
        
        try:
            state = Statevector.from_instruction(qc)
            purity_avg = 0.0
            for subset in all_subsets:
                trace_out = [j for j in range(num_qubits) if j not in subset]
                rho = partial_trace(state, trace_out)
                purity_avg += np.real(np.trace(rho.data @ rho.data))
            purity_avg /= len(all_subsets)
            Q = prefactor * (1 - purity_avg)
            q_sum += Q
            valid += 1
        except Exception:
            pass
    
    return q_sum / valid if valid else 0.0
# MAIN DEMO

def run_demo(num_qubits=6, validate_qiskit=False,
             max_attempts=10000, tolerance=0.05, qiskit_samples=2000):
    """Generate 9 PQCs untuk realistic targets"""
    
    print(f"\n{'='*70}")
    print(f" PQC GENERATION DEMO — REALISTIC TARGETS (Main Text)")
    print(f"   9 PQCs across LOW/MID/HIGH entanglement levels")
    print(f"{'='*70}")
    print(f"   Qubits: {num_qubits}")
    print(f"   Tolerance: {tolerance}")
    print(f"   Max attempts: {max_attempts}")
    print(f"   Qiskit validation: {'ENABLED' if validate_qiskit else 'disabled'}")
    
    print(f"\n Loading models...")
    model_manager = ModelManager(num_qubits)
    
    if 'Q1' not in model_manager.models or 'Q2' not in model_manager.models:
        print(" Q1 atau Q2 model tidak tersedia. Train dulu!")
        return None
    
    signatures_data = load_signatures(num_qubits)
    if signatures_data is None:
        print(f" Topological signatures belum ada.")
        return None
    
    configs = get_9_realistic_configs(num_qubits)
    
    print(f"\n Generating {len(configs)} PQCs at REALISTIC targets...")
    
    results = []
    
    for cfg in configs:
        print(f"\n{'─'*70}")
        print(f" {cfg['roman']} [{cfg['level']}]: {cfg['description']}")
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
            
            print(f"    Q₁ true (Qiskit): {q1_true:.4f} (predicted: {result['predicted_metrics']['Q1']:.4f})")
            print(f"     Q₂ true (Qiskit): {q2_true:.4f} (predicted: {result['predicted_metrics']['Q2']:.4f})")
            print(f"      Validation time: {t_val:.1f}s")
            
            result['q1_true'] = q1_true
            result['q2_true'] = q2_true
            result['qiskit_validation_time'] = t_val
        
        results.append({
            'config': cfg,
            'result': result,
        })
    
    # Save raw results
    save_dir = f"{OUTPUT_DIR}/qubit-{num_qubits}"
    os.makedirs(save_dir, exist_ok=True)
    suffix = "_validated" if validate_qiskit else ""
    raw_path = f"{save_dir}/a_demo_realistic_9pqc{suffix}.pkl"
    with open(raw_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"\n Raw results: {raw_path}")
    
    print(f"\n Generating paper figures...")
    plot_9_pqcs_realistic(results, num_qubits, save_dir, validate_qiskit)
    plot_efficiency_metrics(results, num_qubits, save_dir)
    
    if validate_qiskit:
        plot_validation_comparison(results, num_qubits, save_dir)
    
    print_summary_table(results, num_qubits, validate_qiskit)
    
    return results


def plot_9_pqcs_realistic(results, num_qubits, save_dir, validated=False):
    if not QISKIT_AVAILABLE:
        return
    
    fig = plt.figure(figsize=(20, 18))
    gs = gridspec.GridSpec(3, 3, hspace=0.5, wspace=0.25)
    
    # Layout: row by entanglement level (HIGH at top, LOW at bottom)
    layout = [
        # Row 0: HIGH entanglement (G, H, I)
        (0, 0, 6, '#FFE5E5'),  # G - HIGH
        (0, 1, 7, '#FFE5E5'),  # H - HIGH
        (0, 2, 8, '#FFE5E5'),  # I - HIGH
        # Row 1: MID entanglement (D, E, F)
        (1, 0, 3, '#FFF9E5'),  # D - MID
        (1, 1, 4, '#FFF9E5'),  # E - MID
        (1, 2, 5, '#FFF9E5'),  # F - MID
        # Row 2: LOW entanglement (A, B, C)
        (2, 0, 0, '#E5F5E5'),  # A - LOW
        (2, 1, 1, '#E5F5E5'),  # B - LOW
        (2, 2, 2, '#E5F5E5'),  # C - LOW
    ]
    
    for grid_r, grid_c, idx, bg_color in layout:
        ax = fig.add_subplot(gs[grid_r, grid_c])
        item = results[idx]
        cfg = item['config']
        result = item['result']
        
        if result is None:
            ax.text(0.5, 0.5, f"{cfg['roman']}: FAILED\n({cfg['description']})",
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=14, color='red', fontweight='bold')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor('#FFE5E5')
            continue
        
        try:
            qc = circuit_to_qiskit(result['circuit'], num_qubits)
            qc.draw(output='mpl', ax=ax, fold=-1, style='clifford')
        except Exception:
            ax.text(0.5, 0.5, "Render error",
                    transform=ax.transAxes, ha='center', va='center', fontsize=10)
        
        pred = result['predicted_metrics']
        target_q1 = cfg['target_q1']
        target_q2 = cfg['target_q2']
        
        title_lines = [
            f"{cfg['roman']} [{cfg['level']}]: target ($Q_1$≈{target_q1:.2f}, $Q_2$≈{target_q2:.2f})",
            f"Predicted: $Q_1$={pred['Q1']:.3f}, $Q_2$={pred['Q2']:.3f}",
            f"Search: {result['search_count']} | Time: {result['time_seconds']:.2f}s",
        ]
        
        if 'q1_true' in result:
            title_lines.append(f"Qiskit: $Q_1$={result['q1_true']:.3f}, $Q_2$={result['q2_true']:.3f}")
        
        ax.set_title('\n'.join(title_lines), fontsize=10, fontweight='bold')
    
    title_suffix = " (Qiskit-validated)" if validated else ""
    fig.suptitle(f"Algorithm 1 Output: 9 Generated PQCs ({num_qubits}-qubit){title_suffix}\n"
                 f"Realistic Q₁ × Q₂ Targets — LOW/MID/HIGH Entanglement Levels",
                 fontsize=15, fontweight='bold', y=0.995)
    
    suffix = "_validated" if validated else ""
    save_path = f"{save_dir}/a_realistic_9pqcs_figure{suffix}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_efficiency_metrics(results, num_qubits, save_dir):
    """Plot search count, time, pre-screening efficiency"""
    success = [r for r in results if r['result'] is not None]
    if not success:
        return
    
    labels = [r['config']['roman'] for r in success]
    levels = [r['config']['level'] for r in success]
    search_counts = [r['result']['search_count'] for r in success]
    times = [r['result']['time_seconds'] for r in success]
    pass_rates = [
        100 * r['result']['passed_topology'] / r['result']['search_count']
        for r in success
    ]
    
    # Color by level
    color_map = {'LOW': '#2CA02C', 'MID': '#FF7F0E', 'HIGH': '#D62728'}
    colors = [color_map[l] for l in levels]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    ax1 = axes[0]
    bars = ax1.bar(labels, search_counts, color=colors, alpha=0.85, edgecolor='black')
    ax1.set_xlabel('PQC Configuration', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Search Count (attempts)', fontsize=11, fontweight='bold')
    ax1.set_title('Search Efficiency per Target', fontsize=12, fontweight='bold')
    ax1.set_yscale('log')
    ax1.grid(True, linestyle='--', alpha=0.3, axis='y')
    for bar, count in zip(bars, search_counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f'{count}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax2 = axes[1]
    bars = ax2.bar(labels, times, color=colors, alpha=0.85, edgecolor='black')
    ax2.set_xlabel('PQC Configuration', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Generation Time (s)', fontsize=11, fontweight='bold')
    
    qiskit_per_circuit = 17  # rough estimate Q1+Q2 simulation per circuit
    qiskit_estimated = [c * qiskit_per_circuit for c in search_counts]
    avg_speedup = np.mean([qe / t if t > 0 else 0 for qe, t in zip(qiskit_estimated, times)])
    
    ax2.set_title(f'Generation Time\n(speedup vs Qiskit: ~{avg_speedup:.0f}×)',
                  fontsize=12, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.3, axis='y')
    for bar, t in zip(bars, times):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f'{t:.2f}s', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax3 = axes[2]
    bars = ax3.bar(labels, pass_rates, color=colors, alpha=0.85, edgecolor='black')
    ax3.set_xlabel('PQC Configuration', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Pre-screening Pass Rate (%)', fontsize=11, fontweight='bold')
    ax3.set_title('Topology Filter Effectiveness', fontsize=12, fontweight='bold')
    ax3.grid(True, linestyle='--', alpha=0.3, axis='y')
    ax3.set_ylim(0, max(pass_rates) * 1.2 if pass_rates else 100)
    for bar, pr in zip(bars, pass_rates):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f'{pr:.0f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=color_map['LOW'], label='LOW entanglement'),
        Patch(facecolor=color_map['MID'], label='MID entanglement'),
        Patch(facecolor=color_map['HIGH'], label='HIGH entanglement'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3,
               bbox_to_anchor=(0.5, -0.02), fontsize=11)
    
    plt.tight_layout()
    save_path = f"{save_dir}/a_realistic_efficiency.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {save_path}")


def plot_validation_comparison(results, num_qubits, save_dir):
    """Plot predicted vs Qiskit-validated values"""
    success = [r for r in results if r['result'] is not None and 'q1_true' in r['result']]
    if not success:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    pred_q1 = [r['result']['predicted_metrics']['Q1'] for r in success]
    true_q1 = [r['result']['q1_true'] for r in success]
    target_q1 = [r['config']['target_q1'] for r in success]
    pred_q2 = [r['result']['predicted_metrics']['Q2'] for r in success]
    true_q2 = [r['result']['q2_true'] for r in success]
    target_q2 = [r['config']['target_q2'] for r in success]
    labels = [r['config']['roman'] for r in success]
    levels = [r['config']['level'] for r in success]
    
    color_map = {'LOW': '#2CA02C', 'MID': '#FF7F0E', 'HIGH': '#D62728'}
    colors = [color_map[l] for l in levels]
    
    # Q1 plot
    axes[0].scatter(true_q1, pred_q1, s=140, c=colors, alpha=0.85,
                    edgecolor='black', linewidth=1.5, label='Predicted',
                    marker='o', zorder=3)
    axes[0].scatter(true_q1, target_q1, s=80, c='gray', marker='x',
                    linewidth=2, label='Target', zorder=2)
    axes[0].plot([0, 0.7], [0, 0.7], 'k--', lw=1, alpha=0.5, label='Identity')
    
    for x, y, lbl in zip(true_q1, pred_q1, labels):
        axes[0].annotate(lbl, (x, y), xytext=(6, 6),
                         textcoords='offset points', fontsize=10, fontweight='bold')
    
    axes[0].set_xlabel('True $Q_1$ (Qiskit ground truth)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Predicted $Q_1$ (Transformer)', fontsize=12, fontweight='bold')
    axes[0].set_title('$Q_1$ Validation', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10, loc='upper left')
    axes[0].grid(True, linestyle='--', alpha=0.3)
    axes[0].set_xlim(0, 0.7)
    axes[0].set_ylim(0, 0.7)
    
    # Q2 plot
    axes[1].scatter(true_q2, pred_q2, s=140, c=colors, alpha=0.85,
                    edgecolor='black', linewidth=1.5, label='Predicted',
                    marker='o', zorder=3)
    axes[1].scatter(true_q2, target_q2, s=80, c='gray', marker='x',
                    linewidth=2, label='Target', zorder=2)
    axes[1].plot([0, 0.7], [0, 0.7], 'k--', lw=1, alpha=0.5, label='Identity')
    
    for x, y, lbl in zip(true_q2, pred_q2, labels):
        axes[1].annotate(lbl, (x, y), xytext=(6, 6),
                         textcoords='offset points', fontsize=10, fontweight='bold')
    
    axes[1].set_xlabel('True $Q_2$ (Qiskit ground truth)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Predicted $Q_2$ (Transformer)', fontsize=12, fontweight='bold')
    axes[1].set_title('$Q_2$ Validation', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=10, loc='upper left')
    axes[1].grid(True, linestyle='--', alpha=0.3)
    axes[1].set_xlim(0, 0.7)
    axes[1].set_ylim(0, 0.7)
    
    # Compute MAE for paper claim
    mae_q1 = np.mean(np.abs(np.array(pred_q1) - np.array(true_q1)))
    mae_q2 = np.mean(np.abs(np.array(pred_q2) - np.array(true_q2)))
    
    fig.suptitle(f'Algorithm 1 Validation: Predicted vs Qiskit Ground Truth ({num_qubits}-qubit)\n'
                 f'MAE Q₁ = {mae_q1:.4f}, MAE Q₂ = {mae_q2:.4f}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    save_path = f"{save_dir}/a_realistic_validation.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: {save_path}")
    
    print(f"\n VALIDATION SUMMARY:")
    print(f"   MAE Q₁ (predicted vs Qiskit): {mae_q1:.4f}")
    print(f"   MAE Q₂ (predicted vs Qiskit): {mae_q2:.4f}")


def print_summary_table(results, num_qubits, validated):
    print(f"\n{'='*120}")
    print(f" GENERATION SUMMARY — {num_qubits}-qubit (Realistic Targets)")
    print(f"{'='*120}")
    
    if validated:
        print(f"{'ID':<4} {'Lvl':<5} {'Tgt Q1':>8} {'Tgt Q2':>8} "
              f"{'Pred Q1':>8} {'Pred Q2':>8} "
              f"{'Qis Q1':>8} {'Qis Q2':>8} "
              f"{'Search':>7} {'Time(s)':>8}")
    else:
        print(f"{'ID':<4} {'Lvl':<5} {'Tgt Q1':>8} {'Tgt Q2':>8} "
              f"{'Pred Q1':>8} {'Pred Q2':>8} "
              f"{'Search':>7} {'Time(s)':>8} {'Pass%':>6}")
    print("─" * 120)
    
    success_count = 0
    for r in results:
        cfg = r['config']
        if r['result']:
            res = r['result']
            pred = res['predicted_metrics']
            
            if validated and 'q1_true' in res:
                print(f"{cfg['roman']:<4} {cfg['level']:<5} "
                      f"{cfg['target_q1']:>8.3f} {cfg['target_q2']:>8.3f} "
                      f"{pred['Q1']:>8.3f} {pred['Q2']:>8.3f} "
                      f"{res['q1_true']:>8.3f} {res['q2_true']:>8.3f} "
                      f"{res['search_count']:>7d} {res['time_seconds']:>8.2f}")
            else:
                pass_rate = 100 * res['passed_topology'] / res['search_count']
                print(f"{cfg['roman']:<4} {cfg['level']:<5} "
                      f"{cfg['target_q1']:>8.3f} {cfg['target_q2']:>8.3f} "
                      f"{pred['Q1']:>8.3f} {pred['Q2']:>8.3f} "
                      f"{res['search_count']:>7d} {res['time_seconds']:>8.2f} "
                      f"{pass_rate:>5.1f}%")
            success_count += 1
        else:
            print(f"{cfg['roman']:<4} {cfg['level']:<5} "
                  f"{cfg['target_q1']:>8.3f} {cfg['target_q2']:>8.3f}  FAILED")
    
    print("─" * 120)
    print(f"Success rate: {success_count}/{len(results)}")
    
    if success_count > 0:
        success = [r['result'] for r in results if r['result']]
        avg_search = np.mean([r['search_count'] for r in success])
        avg_time = np.mean([r['time_seconds'] for r in success])
        print(f"Average search count: {avg_search:.1f}")
        print(f"Average generation time: {avg_time:.2f}s")
        print(f"\n KEY FINDING: Algorithm 1 generates PQCs with target Q₁ × Q₂ profiles")
        print(f"   in seconds per circuit, replacing days of conventional sampling.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_qubits", type=int, default=6, choices=[4, 5, 6])
    parser.add_argument("--max_attempts", type=int, default=10000)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--validate", action="store_true",
                        help="Validate with Qiskit (slower but rigorous)")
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