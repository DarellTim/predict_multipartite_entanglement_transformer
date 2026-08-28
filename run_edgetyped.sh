
set -e
BASE_DIR="${BASE_DIR:-GeneratedCircuits}"
QUICK="$@"   # pass-through, e.g. --epochs 5 --n_seeds 2

echo "############ base_dir=$BASE_DIR  extra_args='$QUICK' ############"
for ET in 1 0; do                 # 1 = typed (new encoding), 0 = baseline
  for M in q1 q2; do
    echo ""
    echo ">>>>>>>> TRAIN metric=$M edge_typed=$ET"
    python a_edgetyped_train.py --metric "$M" --qubit all --edge_typed "$ET" \
        --base_dir "$BASE_DIR" $QUICK
  done
done

echo ""
echo ">>>>>>>> COMPARE"
python a_edgetyped_compare.py --base_dir "$BASE_DIR"
echo ""
echo "DONE. Table above + CSV at a_results_edgetyped/edgetyped_comparison.csv"