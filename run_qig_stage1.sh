
set -e
BASE_DIR="${BASE_DIR:-GeneratedCircuits}"
QUICK="$@"

echo ">>> [1/3] QIG encoding"
python qig_encoding.py --base_dir "$BASE_DIR"

echo ">>> [2/3] training gate / qig / fusion (Q1 & Q2)"
for M in q1 q2; do
  for V in gate qig fusion; do
    echo "    -- $M / $V"
    python a_qig_train.py --metric "$M" --qubit all --variant "$V" \
        --base_dir "$BASE_DIR" $QUICK
  done
done

echo ">>> [3/3] compare + verdict"
python a_qig_compare.py --base_dir "$BASE_DIR"
echo ""
echo "DONE. Verdict above + CSV at a_results_qig/qig_comparison.csv"