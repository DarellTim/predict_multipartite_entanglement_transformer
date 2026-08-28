# Transformer for Multipartite Entanglement Prediction in PQCs

Predicting Meyer–Wallach (Q₁) and second-order Scott (Q₂) entanglement measures in parameterized quantum circuits using a DAG-encoded graph transformer.

---

## Requirements

```bash
pip install torch numpy scipy scikit-learn matplotlib seaborn qiskit tqdm
```

Python 3.10+, CUDA GPU recommended.

---

## Repository Structure

```
.
├── paper_model_transformer.py        # Model architecture (DAG Transformer)
│
├── a_paper_q1_split_traintest.py     # Step 1 — Split data Q1
├── a_paper_q1_train_multiseed.py     # Step 2 — Train Q1
├── a_paper_q1_evaluation_scatter.py  # Step 4a — Scatter plot Q1
├── a_paper_q1_loss_curve.py          # Step 4b — Loss curve Q1
├── a_paper_q1_inference_speed.py     # Step 4c — Inference speed Q1
│
├── a_paper_q2_split_traintest.py     # Step 1 — Split data Q2
├── a_paper_q2_train_multiseed.py     # Step 3 — Train Q2
├── a_paper_q2_evaluation_scatter.py  # Step 4a — Scatter plot Q2
├── a_paper_q2_loss_curve.py          # Step 4b — Loss curve Q2
├── a_paper_q2_inference_speed.py     # Step 4c — Inference speed Q2
│
├── a_paper_q1q2_losscurve.py         # Combined Q1+Q2 loss curves
├── a_paper_plot_circuit_properties.py
├── a_paper_topological_analysis.py   # Step 5 — Topological analysis
├── a_paper_pqc_generator.py          # Step 5 — PQC generator (Algorithm 1)
├── a_paper_generation_demo_realistic.py
├── a_paper_generation_demo_grid.py
│
├── a_paper_ablation_fast.py          # Step 6 — Ablation study
├── a_paper_ablation_plot.py          # Step 6 — Ablation plot
│
├── a_diagnose_saturation.py          # Step 7 — Saturation analysis
├── a_train_anti_saturation.py        # Step 7 — Anti-saturation training
├── a_evaluate_anti_saturation.py     # Step 7 — Evaluate saturation
│
├── a_figure_A1_combined.py           # Appendix A1
├── a_figure_A1_distribution_convergence.py
├── a_figure_A2_normalized_rmse.py    # Appendix A2
├── a_figure_A2_rmse_vs_sampling.py
│
├── GeneratedCircuits/                # Dataset Q1+Q2
│   └── qubit-{4,5,6,Mix}/
│       ├── Graph_Entanglement/       # Q1: list_graph, list_adj, list_ent, list_circuit
│       ├── Graph_Scott2/             # Q2: list_graph, list_adj, list_scott2, list_circuit
│       └── a_{train,test}_indices_q{1,2}.pkl
│
├── a_Model_Entanglement_Q1/          # Trained Q1 models (10 seeds × 4 configs)
├── a_Model_Scott2_Q2/                # Trained Q2 models (10 seeds × 4 configs)
│
├── a_results_q1/                     # Q1 evaluation outputs
├── a_results_q2/                     # Q2 evaluation outputs
├── a_results_ablation/               # Ablation outputs
├── a_results_saturation/             # Saturation analysis outputs
├── a_results_generation/             # Topological analysis outputs
├── a_results_combined/               # Combined outputs
└── figures_appendix/                 # Appendix figures
```

---

## How to Reproduce

### Scenario A — Regenerate figures only 

Use this if `a_Model_Entanglement_Q1/` and `a_Model_Scott2_Q2/` already exist.

```bash
# Scatter plots
python a_paper_q1_evaluation_scatter.py
python a_paper_q2_evaluation_scatter.py

# Loss curves
python a_paper_q1q2_losscurve.py

# Inference speed
python a_paper_q1_inference_speed.py

# Circuit properties
python a_paper_plot_circuit_properties.py

# Topological analysis
python a_paper_topological_analysis.py
python a_paper_generation_demo_realistic.py

# Appendix figures
python a_figure_A1_combined.py
python a_figure_A2_rmse_vs_sampling.py
```

---

### Scenario B — Re-train from existing data 

Use this if `GeneratedCircuits/` already exists but you want to re-train.

**Step 1 — Split train/test (skip if `a_train_indices_*.pkl` already exists)**

```bash
python a_paper_q1_split_traintest.py
python a_paper_q2_split_traintest.py
```

**Step 2 — Train Q₁** (~30-45 minutes)

```bash
python a_paper_q1_train_multiseed.py --qubit 4
python a_paper_q1_train_multiseed.py --qubit 5
python a_paper_q1_train_multiseed.py --qubit 6
python a_paper_q1_train_multiseed.py --qubit Mix
```

**Step 3 — Train Q₂** (~30-45 minutes)

```bash
python a_paper_q2_train_multiseed.py --qubit 4
python a_paper_q2_train_multiseed.py --qubit 5
python a_paper_q2_train_multiseed.py --qubit 6
python a_paper_q2_train_multiseed.py --qubit Mix
```

**Step 4 — Generate figures** (same as Scenario A above)

---

### Scenario C — Full reproduction from scratch 


**Step 0b — Compute Q₁ and Q₂ ground truth** (requires Qiskit, slowest step)

```bash
python paper_ent_calculation_1.py   # Q1 Meyer-Wallach
python paper_scott_calc_1.py        # Q2 Scott Order-2
```

**Step 0c — DAG encoding**

```bash
python paper_graph_encoding_2.py    # encode ke Graph_Entanglement/
python paper_scott_graph_2.py       # encode ke Graph_Scott2/
```

**Then continue with Steps 1–4 from Scenario B.**

---

### Optional: Ablation Study (~3-4 jam)

```bash
python a_paper_ablation_fast.py --metric Q1 --qubit all --n_seeds 5
python a_paper_ablation_plot.py --metric Q1 --n_seeds 5
```

Output: `a_results_ablation/a_PAPER_FIGURE_ablation_Q1.png`

---

### Optional: Saturation Analysis (Appendix G, ~2-3 jam)

```bash
python a_diagnose_saturation.py --qubit all --metric both
python a_train_anti_saturation.py --qubit all --metric Q1
python a_train_anti_saturation.py --qubit all --metric Q2
python a_evaluate_anti_saturation.py --qubit all --metric both
```

Output: `a_results_saturation/`

---

## Training Protocol (Audit-Aligned)

| Parameter | Value |
|-----------|-------|
| Seeds | 10 × {0, 1000, 2000, ..., 9000} |
| Epochs | 100 |
| Model selection | Final epoch (no validation-based selection) |
| Optimizer | Adam (lr=0.001) + CosineAnnealing |
| Batch size | 64 |
| Architecture | 2 layers, 2 heads, 32 hidden dim |

---

## Results

| Metric | Qubit | RMSE | ρ | τ | R² |
|--------|-------|------|------|------|------|
| Q₁ | 4 | 0.0567 | 0.918 | 0.755 | 0.821 |
| Q₁ | 5 | 0.0576 | 0.909 | 0.735 | 0.795 |
| Q₁ | 6 | 0.0544 | 0.903 | 0.726 | 0.779 |
| Q₁ | Mix | **0.0531** | **0.923** | **0.758** | **0.821** |
| Q₂ | 4 | **0.0485** | 0.919 | 0.756 | 0.820 |
| Q₂ | 5 | 0.0540 | 0.918 | 0.752 | 0.789 |
| Q₂ | 6 | 0.0522 | 0.898 | 0.718 | 0.778 |
| Q₂ | Mix | **0.0493** | **0.927** | **0.766** | **0.825** |

Inference speedup: up to **1.79 × 10⁵×** vs Qiskit (batch N=1000, 6-qubit).

---

## Citation

```bibtex
@article{tarigan2026transformer,
  title={Graph-Based Transformer for Multipartite Entanglement Prediction in Parameterized Quantum Circuits},
  author={Tarigan, Darell Timothy and Shiddiq, Fadhil Fatih and Prihadi, Hadyan L. and
          Dwiputra, Donny and Kosasih, Jusak Sali and Sarwono, Yanoar P. and Zen, Freddy P.},
  journal={Advanced Quantum Technologies},
  year={2026},
  publisher={Wiley-VCH}
}
```

---

## Contact

- **Yanoar P. Sarwono** (corresponding) — yano001@brin.go.id
- **Darell Timothy Tarigan** (lead developer)