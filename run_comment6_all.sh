
set -e

echo "=========================================="
echo "  Comment #6: 8-Qubit Zero-Shot Pipeline"
echo "=========================================="

START=$(date +%s)

# Phase 1: Repad existing datasets
echo ""
echo "[1/5] Repadding 4/5/6-qubit datasets to max_nodes=70..."
python repad_datasets.py

# Phase 2: Generate 8-qubit pilot dataset
echo ""
echo "[2/5] Generating 200 8-qubit pilot circuits + ground truth..."
python generate_8qubit_pilot.py --n_circuits 200 --sampling_iter 500

# Phase 3: Train padded Mix Q1 model
echo ""
echo "[3/5] Training padded Mix Q1 model (3 seeds)..."
python train_padded_mix.py --metric Q1 --n_seeds 3

# Phase 4: Train padded Mix Q2 model
echo ""
echo "[4/5] Training padded Mix Q2 model (3 seeds)..."
python train_padded_mix.py --metric Q2 --n_seeds 3

# Phase 5: Zero-shot evaluation + scaling
echo ""
echo "[5/5] Running zero-shot 8-qubit evaluation + scaling analysis..."
python eval_8qubit_zeroshot.py

END=$(date +%s)
ELAPSED=$((END - START))
echo ""
echo "=========================================="
echo "  Total time: $((ELAPSED/60)) min $((ELAPSED%60)) sec"
echo "=========================================="
echo ""
echo "Send these files to Claude for finalization:"
echo "  - a_results_comment6_zeroshot/zeroshot_8qubit_summary.csv"
echo "  - a_results_comment6_zeroshot/scaling_analysis.csv"