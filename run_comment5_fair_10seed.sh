
set -e

echo "============================================================"
echo "  Comment #5 — 10-Seed Fair Comparison (apples-to-apples)"
echo "  Variants: GCN-flatten, GAT-flatten, Transformer-masked"
echo "  Mix dataset only, 3 variants × 2 metrics × 10 seeds = 60 runs"
echo "============================================================"

START=$(date +%s)

echo ""
echo "[1/2] Q1 — Mix (10 seeds, fair pooling)"
python comment5_verify_pooling.py --metric Q1 \
  --seeds 0,1000,2000,3000,4000,5000,6000,7000,8000,9000

echo ""
echo "[2/2] Q2 — Mix (10 seeds, fair pooling)"
python comment5_verify_pooling.py --metric Q2 \
  --seeds 0,1000,2000,3000,4000,5000,6000,7000,8000,9000

END=$(date +%s)
ELAPSED=$((END - START))
echo ""
echo "============================================================"
echo "  Total time: $((ELAPSED/60)) min"
echo "============================================================"
echo ""
echo "Send to Claude:"
echo "  - a_results_comment5_verify/verify_Q1.csv"
echo "  - a_results_comment5_verify/verify_Q2.csv"
echo "  - Console output (with per-seed RMSEs)"