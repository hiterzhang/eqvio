#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/run_euroc_bag_and_evaluate.sh [BAG] [options]

Default BAG:
  data/euroc/V2_03_difficult.bag

Options:
  --display          Show EqVIO visualisation while running.
  --stop SECONDS     Stop after SECONDS, useful for quick tests.
  --output DIR       Output directory. Default: <bag_without_.bag>_EQVIO_output
  --config FILE      EqVIO config. Default: configs/EQVIO_config_EuRoC_stationary.yaml
  -h, --help         Show this help.

Examples:
  scripts/run_euroc_bag_and_evaluate.sh
  scripts/run_euroc_bag_and_evaluate.sh --stop 3
  scripts/run_euroc_bag_and_evaluate.sh data/euroc/V2_03_difficult.bag --display
EOF
}

bag="data/euroc/V2_03_difficult.bag"
config="configs/EQVIO_config_EuRoC_stationary.yaml"
output_dir=""
stop_seconds=""
display_flag=0

if [[ $# -gt 0 && "${1:-}" != --* ]]; then
  bag="$1"
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --display)
      display_flag=1
      shift
      ;;
    --stop)
      stop_seconds="${2:?--stop needs a value}"
      shift 2
      ;;
    --output)
      output_dir="${2:?--output needs a value}"
      shift 2
      ;;
    --config)
      config="${2:?--config needs a value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$bag" ]]; then
  echo "Bag not found: $bag" >&2
  exit 1
fi

bag_base="${bag%.bag}"
if [[ -z "$output_dir" ]]; then
  output_dir="${bag_base}_EQVIO_output"
fi

raw_gt="${bag_base}_vicon_raw.csv"
gt_csv="${bag_base}_ground_truth.csv"

eqvio_cmd=(./build/eqvio_opt "$bag" "$config" --mode ros --timing --output "$output_dir")
if [[ -n "$stop_seconds" ]]; then
  eqvio_cmd+=(--stop "$stop_seconds")
fi
if [[ "$display_flag" -eq 1 ]]; then
  eqvio_cmd+=(--display)
fi

echo "[1/3] Running EqVIO"
printf '  %q' "${eqvio_cmd[@]}"
printf '\n'
"${eqvio_cmd[@]}"

echo "[2/3] Preparing Vicon ground truth"
if [[ ! -f "$gt_csv" || "$bag" -nt "$gt_csv" ]]; then
  rostopic echo -b "$bag" -p /vicon/firefly_sbx/firefly_sbx > "$raw_gt"
  python3 scripts/export_euroc_vicon_groundtruth.py "$raw_gt" "$gt_csv"
else
  echo "$gt_csv"
fi

echo "[3/3] Evaluating and plotting"
python3 scripts/evaluate_eqvio_output.py \
  "$output_dir" \
  --groundtruth "$gt_csv" \
  --groundtruth-format xw

echo
echo "Done."
echo "Output:   $output_dir"
echo "Analysis: $output_dir/analysis"
echo "Summary:  $output_dir/analysis/summary.md"
