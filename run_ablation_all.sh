

set -e  # Exit on error

echo "============================================================"
echo "  Comment #1 Ablation — DAG Encoding Variants"
echo "  3 variants × 2 metrics × 4 datasets × 3 seeds = 72 runs"
echo "============================================================"

START=$(date +%s)

# Q1 (Meyer-Wallach)
echo ""
echo "[1/8] Q1 — 4-qubit"
python comment1_ablation_train.py --metric Q1 --qubit 4 --n_seeds 3

echo ""
echo "[2/8] Q1 — 5-qubit"
python comment1_ablation_train.py --metric Q1 --qubit 5 --n_seeds 3

echo ""
echo "[3/8] Q1 — 6-qubit"
python comment1_ablation_train.py --metric Q1 --qubit 6 --n_seeds 3

echo ""
echo "[4/8] Q1 — Mix"
python comment1_ablation_train.py --metric Q1 --qubit Mix --n_seeds 3

# Q2 (Scott Order-2)
echo ""
echo "[5/8] Q2 — 4-qubit"
python comment1_ablation_train.py --metric Q2 --qubit 4 --n_seeds 3

echo ""
echo "[6/8] Q2 — 5-qubit"
python comment1_ablation_train.py --metric Q2 --qubit 5 --n_seeds 3

echo ""
echo "[7/8] Q2 — 6-qubit"
python comment1_ablation_train.py --metric Q2 --qubit 6 --n_seeds 3

echo ""
echo "[8/8] Q2 — Mix"
python comment1_ablation_train.py --metric Q2 --qubit Mix --n_seeds 3

# Final aggregation
echo ""
echo "============================================================"
echo "  All training done. Running analysis..."
echo "============================================================"
python comment1_ablation_analyze.py

END=$(date +%s)
ELAPSED=$((END - START))
echo ""
echo "Total time: $((ELAPSED/60)) min $((ELAPSED%60)) sec"