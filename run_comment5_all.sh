
set -e

echo "============================================================"
echo "  Comment #5 — GNN Baselines (GCN + GAT)"
echo "  2 models × 2 metrics × 4 datasets × 10 seeds = 160 runs"
echo "============================================================"

START=$(date +%s)

for MODEL in GCN GAT; do
  for METRIC in Q1 Q2; do
    for QUBIT in 4 5 6 Mix; do
      echo ""
      echo ">>> $MODEL — $METRIC — $QUBIT"
      python comment5_train_gnn.py --model $MODEL --metric $METRIC --qubit $QUBIT
    done
  done
done

echo ""
echo "============================================================"
echo "  Running comparison analysis..."
echo "============================================================"
python comment5_analyze.py

END=$(date +%s)
ELAPSED=$((END - START))
echo ""
echo "Total time: $((ELAPSED/60)) min"
echo ""
echo "Send to Claude: a_results_comment5_gnn/benchmark_comparison.csv"