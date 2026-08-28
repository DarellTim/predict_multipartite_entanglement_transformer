
set -e

echo "============================================================"
echo "  Comment #1 — 10-Seed Ablation on Mix (statistical power)"
echo "  3 variants × 2 metrics × 10 seeds = 60 runs"
echo "============================================================"

START=$(date +%s)

echo ""
echo "[1/2] Q1 — Mix (10 seeds)"
python comment1_ablation_train.py --metric Q1 --qubit Mix --seeds 0,1000,2000,3000,4000,5000,6000,7000,8000,9000

echo ""
echo "[2/2] Q2 — Mix (10 seeds)"
python comment1_ablation_train.py --metric Q2 --qubit Mix --seeds 0,1000,2000,3000,4000,5000,6000,7000,8000,9000

echo ""
echo "============================================================"
echo "  Running analysis..."
echo "============================================================"
python comment1_ablation_analyze.py

END=$(date +%s)
ELAPSED=$((END - START))
echo ""
echo "Total time: $((ELAPSED/60)) min"