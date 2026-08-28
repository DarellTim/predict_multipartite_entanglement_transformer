
set -e
BASE_DIR="${BASE_DIR:-GeneratedCircuits}"
QUICK="$@"

echo ">>> [1/3] encode QIG for 7-8"
python qig_encoding_v2.py --base_dir "$BASE_DIR" --qubits 7 8

echo ">>> [2/3] train fusion + gate (Q1 & Q2, qubit 7 & 8)"
for Q in 7 8; do
  for M in q1 q2; do
    for V in fusion gate; do
      echo "    -- q$Q $M $V"
      python a_qig_train_v2.py --metric "$M" --qubit "$Q" --variant "$V" --base_dir "$BASE_DIR" $QUICK
    done
  done
done

echo ">>> [3/3] eval + verdict"
for Q in 7 8; do
  for M in q1 q2; do
    python a_qig_eval_v2.py --metric "$M" --qubit "$Q" --base_dir "$BASE_DIR"
  done
done
echo ""
echo "DONE. Verdicts above + CSVs at a_results_qig/qig_verdict_*.csv"