
import sys
import subprocess
import argparse
import time

PIPELINE = {
    'split': 'a_paper_q2_split_traintest.py',
    'train_4': 'a_paper_q2_train_multiseed.py --qubit 4',
    'train_5': 'a_paper_q2_train_multiseed.py --qubit 5',
    'train_6': 'a_paper_q2_train_multiseed.py --qubit 6',
    'train_Mix': 'a_paper_q2_train_multiseed.py --qubit Mix',
    'eval': 'a_paper_q2_evaluation_scatter.py',
    'loss_curve': 'a_paper_q2_loss_curve.py',
    'ablation_4': 'a_paper_q2_ablation.py --qubit 4',
    'ablation_5': 'a_paper_q2_ablation.py --qubit 5',
    'ablation_6': 'a_paper_q2_ablation.py --qubit 6',
    'ablation_Mix': 'a_paper_q2_ablation.py --qubit Mix',
    'ablation_plot': 'a_paper_q2_ablation_plot.py',
    'inference_speed': 'a_paper_q2_inference_speed.py',
}

GROUPS = {
    'split': ['split'],
    'train': ['train_4', 'train_5', 'train_6', 'train_Mix'],
    'eval': ['eval', 'loss_curve'],
    'ablation': ['ablation_4', 'ablation_5', 'ablation_6', 'ablation_Mix', 'ablation_plot'],
    'inference': ['inference_speed'],
    'all': ['split',
            'train_4', 'train_5', 'train_6', 'train_Mix',
            'eval', 'loss_curve',
            'inference_speed'],
    'all_with_ablation': ['split',
                          'train_4', 'train_5', 'train_6', 'train_Mix',
                          'eval', 'loss_curve',
                          'ablation_4', 'ablation_5', 'ablation_6', 'ablation_Mix',
                          'ablation_plot',
                          'inference_speed'],
}


def run_step(step_key):
    cmd = PIPELINE[step_key]
    print(f"\n{'='*70}\n RUNNING: {step_key}\n   python {cmd}\n{'='*70}")
    t_start = time.time()
    result = subprocess.run(f"python {cmd}", shell=True)
    elapsed = time.time() - t_start
    print(f"\n Step '{step_key}' selesai dalam {elapsed:.1f}s")
    if result.returncode != 0:
        print(f" FAILED!")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=str, default="all",
                        choices=list(GROUPS.keys()) + list(PIPELINE.keys()))
    args = parser.parse_args()
    
    steps = GROUPS[args.step] if args.step in GROUPS else [args.step]
    print(f" PIPELINE Scott-2 (Q₂) — Audit-Aligned\n   Steps: {steps}\n")
    
    for step in steps:
        run_step(step)
    
    print(f"\nfinsihed")


if __name__ == '__main__':
    main()