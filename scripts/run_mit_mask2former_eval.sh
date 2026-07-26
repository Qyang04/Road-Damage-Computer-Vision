#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

checkpoint=""
forwarded=()
while (($#)); do
  case "$1" in
    --checkpoint)
      if (($# < 2)); then
        echo "ERROR: --checkpoint requires a path" >&2
        exit 2
      fi
      checkpoint="$2"
      shift 2
      ;;
    *)
      forwarded+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$checkpoint" ]]; then
  echo "ERROR: --checkpoint is required" >&2
  exit 2
fi

exec python -m src.evaluation.instance_segmentation \
  --model mit-mask2former \
  --weights "$checkpoint" \
  "${forwarded[@]}"
