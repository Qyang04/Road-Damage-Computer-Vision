#!/usr/bin/env bash
# Track A — A5: evaluate the traditional CV baseline on the real test split
# and save the mAP numbers for the report (expected to be clearly worse than
# the deep models — that's the point of the baseline).
#
# Requires data/splits to exist (run download_datasets.sh --full first).
#
# Usage:
#   bash scripts/run_baseline_eval.sh
set -euo pipefail

cd "$(dirname "$0")/.."

python - <<'PYEOF'
import json
from pathlib import Path

import yaml

from src.evaluation.metrics import evaluate_baseline

with open("config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

splits = Path(config["paths"]["data_splits"])
test_dir = splits / "test"
gt_json = test_dir / "annotations.json"

if not gt_json.exists():
    raise SystemExit(
        f"ERROR: {gt_json} not found - run "
        "`bash scripts/download_datasets.sh --full` first."
    )

print("Evaluating traditional CV baseline on the test split...")
results = evaluate_baseline(str(test_dir), str(gt_json), config)

out_path = Path(config["paths"]["outputs"]) / "reports" / "baseline_metrics.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(f"[OK] Baseline results saved -> {out_path}")
print(json.dumps(results, indent=2))
PYEOF
