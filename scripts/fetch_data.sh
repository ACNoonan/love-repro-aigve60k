#!/usr/bin/env bash
# Fetch the released metadata needed by the local (no-GPU) analyses.
# Run from the repo root:  bash scripts/fetch_data.sh
#
# Downloads ~50 MB. Nothing here is redistributed by this repo — everything
# comes from the original authors' Hub repos under their own licenses.
set -euo pipefail

cd "$(dirname "$0")/.."

command -v hf >/dev/null 2>&1 || {
  echo "error: the 'hf' CLI is required — pip install huggingface_hub" >&2
  exit 1
}

# --- AIGVE-60K metadata (Claims 1, 2, 3, 6) -------------------------------
# data.zip           -> mos1/mos2/video_qa {train,test}.jsonl annotations
# prompt_video3050.jsonl -> the 3,050 prompts and their taxonomy tags
echo "==> AIGVE-60K metadata"
hf download IntMeGroup/AIGVE-60K --repo-type dataset \
  --include "data.zip" "prompt_video3050.jsonl" \
  --local-dir data_meta

if [ ! -d data_meta/data_unzipped/data ]; then
  echo "==> unzipping annotations"
  mkdir -p data_meta/data_unzipped
  unzip -q -o data_meta/data.zip -d data_meta/data_unzipped
fi

# --- Authors' released Stage-1 predictions (Claim 4A) ---------------------
echo "==> Stage-1 released predictions"
hf download IntMeGroup/LOVE-Perception-Stage1 \
  --include "mos1_results.csv" "mos1_metrics.txt" \
  --local-dir ref_metrics

hf download IntMeGroup/LOVE-Correspondence-Stage1 \
  --include "mos2_results.csv" "mos2_metrics.txt" \
  --local-dir ref_metrics_corr

echo
echo "done. now run:"
echo "  python scripts/analyze_dataset.py"
echo "  python scripts/recompute_claim4.py"
