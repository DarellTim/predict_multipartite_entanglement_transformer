
set -e
BASE_DIR="${BASE_DIR:-GeneratedCircuits}"
METRICS="${METRICS:-q2 q1}"
QUICK="$@"

for M in $METRICS; do
  for C in gate_gate gate_big; do
    echo ">>> train control: metric=$M control=$C"
    python a_qig_control_train.py --metric "$M" --qubit all --control "$C" \
        --base_dir "$BASE_DIR" $QUICK
  done
done

echo ">>> evaluating all variants + verdict"
for M in $METRICS; do
  python a_qig_control_eval.py --metric "$M" --base_dir "$BASE_DIR"
done
echo ""
echo "DONE. Verdicts above + CSV at a_results_qig/qig_control_verdict.csv"