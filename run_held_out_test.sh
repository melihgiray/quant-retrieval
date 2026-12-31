#!/usr/bin/env bash
# Score the held-out test split, once. The plan is in docs/HELD_OUT.md.
set -euo pipefail
cd "$(dirname "$0")"

systems=(bm25 minilm_frozen minilm_tuned_epoch3 hybrid)

for name in "${systems[@]}"; do
    if [ -e "results/${name}_test.json" ]; then
        echo "results/${name}_test.json exists. The test split is scored once." >&2
        exit 1
    fi
done
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "Commit or stash changes first, so the results record the code that made them." >&2
    exit 1
fi

check=$(mktemp -d)
trap 'rm -rf "$check"' EXIT
python scripts/evaluate.py --config configs/hybrid.yaml --output "$check/hybrid_val.json"
python - "$check/hybrid_val.json" results/hybrid_val.json <<'PY'
import json
import sys

again, published = (json.load(open(p))["metrics"]["ndcg_at_10"] for p in sys.argv[1:])
print(f"validation nDCG@10: {again:.4f} now, {published:.4f} published")
if abs(again - published) > 0.0005:
    sys.exit("Validation does not reproduce. Test split not touched.")
PY

for name in "${systems[@]}"; do
    python scripts/evaluate.py --config "configs/test/${name}.yaml" --allow-test --save-rankings
done

compare() {
    python -m scripts.compare_runs --baseline "results/$1_test.json" \
        --candidate "results/$2_test.json" --metric "$3" \
        --iterations 10000 --seed 17 --confidence 0.95
}
compare minilm_frozen minilm_tuned_epoch3 ndcg_at_10
compare minilm_tuned_epoch3 hybrid ndcg_at_10
compare minilm_tuned_epoch3 hybrid recall_at_100

python scripts/make_results_table.py
