#!/usr/bin/env bash
set -euo pipefail

gpu=${1:?GPU index required}
dataset=${2:?co3d or re10k required}
rate=${3:?50 or 75 required}
precision=${4:?fp16 or int8_fp8 required}

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
python_bin=${SPARSEVGGT_PYTHON:-python}
checkpoint=${SPARSEVGGT_CHECKPOINT:-facebook/VGGT-1B}

ratios50=0.49130434782608684,0.3173913043478259,0.5086956521739129,0.6478260869565217,0.5956521739130434,0.5782608695652173,0.6304347826086956,0.6652173913043478,0.5608695652173912,0.3695652173913042,0.3869565217391303,0.4739130434782608,0.526086956521739,0.4043478260869564,0.3347826086956521,0.4217391304347825,0.4391304347826086,0.45652173913043465,0.3521739130434781,0.6826086956521739,0.5434782608695651,0.3,0.6130434782608695,0.6999999999999998
ratios75=0.7456521739130434,0.6586956521739129,0.7543478260869564,0.8239130434782608,0.7978260869565216,0.7891304347826086,0.8152173913043477,0.8326086956521738,0.7804347826086956,0.6847826086956521,0.6934782608695651,0.7369565217391303,0.7630434782608695,0.7021739130434782,0.667391304347826,0.7108695652173912,0.7195652173913042,0.7282608695652173,0.676086956521739,0.8413043478260869,0.7717391304347825,0.65,0.8065217391304347,0.8499999999999999

case $rate in
  50) sparse_ratio=0.5; ratios=$ratios50; profile="$repo/results/clean_dual_calibration_v1/profile.json" ;;
  75) sparse_ratio=0.75; ratios=$ratios75; profile="$repo/results/clean_dual_calibration_v1/profile_s75.json" ;;
  *) echo "rate must be 50 or 75" >&2; exit 2 ;;
esac

case $precision in
  fp16) backend=fp16_sparse; extra=() ;;
  int8_fp8) backend=evg_d64_int8_fp8_sparse; extra=(--reuse-backend-workspaces --evg-route-cache-mode replay_only) ;;
  *) echo "precision must be fp16 or int8_fp8" >&2; exit 2 ;;
esac

case $dataset in
  co3d) module=evaluation.evaluate_co3d; dataset_args=(--num-frames 10 --min-num-images 50) ;;
  re10k) module=evaluation.evaluate_re10k; dataset_args=(--num-frames 10) ;;
  *) echo "dataset must be co3d or re10k" >&2; exit 2 ;;
esac

cd "$repo"
output="results/clean_dual_calibration_v1/main_table/${dataset}_s${rate}_${precision}.json"
log="results/clean_dual_calibration_v1/logs/${dataset}_s${rate}_${precision}.log"
exit_file="results/clean_dual_calibration_v1/logs/${dataset}_s${rate}_${precision}.exit"
mkdir -p "$(dirname "$output")" "$(dirname "$log")"
rm -f "$exit_file"

export CUDA_VISIBLE_DEVICES=$gpu
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}
: "${SPARSEVGGT_ANEMOI_ROOT:?Set SPARSEVGGT_ANEMOI_ROOT to the validated Anemoi checkout}"
if [[ $precision == int8_fp8 ]]; then
  : "${SPARSEVGGT_EVG_ROOT:?Set SPARSEVGGT_EVG_ROOT to the validated Anemoi checkout}"
fi

set +e
"$python_bin" -m "$module" \
  --checkpoint "$checkpoint" \
  --attention sparse \
  --sparse-backend "$backend" \
  --sparse-ratio "$sparse_ratio" \
  --layer-sparse-ratios "$ratios" \
  --pool-mode dual_budget \
  --selection-scope all_heads_global_safe \
  --token-layout anemoi_ragged_2d_calibrated \
  --dynamic-selector-profile "$profile" \
  --draft-score-backend anemoi_sm89_fused_pool \
  --global-topk-impl threshold_safe \
  --optimize-attention-glue \
  --dtype float16 \
  --seed 0 \
  --profile \
  --output "$output" \
  --resume \
  "${dataset_args[@]}" \
  "${extra[@]}" >"$log" 2>&1
status=$?
set -e
printf '%s\n' "$status" >"$exit_file"
exit "$status"
