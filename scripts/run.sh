#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile=${1:-smoke}
case "$profile" in
  smoke) workers=${WORKERS:-1} ;;
  a30) workers=${WORKERS:-5} ;;
  *) echo "Use smoke or a30" >&2; exit 2 ;;
esac
config=${CONFIG:-configs/$profile.json}
root=${OUT:-runs/$profile-$(date -u +%Y%m%dT%H%M%SZ)}
source_data=${SOURCE:-data/geometry.jsonl}
k=${K:-2}
split=${SPLIT:-validation}
mkdir -p "$(dirname "$root")"
mkdir "$root"
common=(--data "$root/prepared" --timeout "${LEAN_TIMEOUT:-20}")
if [[ -n ${LEAN_PROJECT:-} ]]; then common+=(--lean-project "$LEAN_PROJECT"); fi
python -m geometry_ppo prepare --source "$source_data" "${common[@]}"
launcher=(python -m geometry_ppo)
if ((workers > 1)); then
  launcher=(python -m torch.distributed.run --standalone --nproc-per-node="$workers" -m geometry_ppo)
fi
common+=(--config "$config")
"${launcher[@]}" eval "${common[@]}" --out "$root/base" --split "$split" --k "$k"
"${launcher[@]}" train "${common[@]}" --out "$root/train"
step=$(python -c 'import json,sys; print("step-%06d" % json.load(open(sys.argv[1]))["updates"])' "$config")
"${launcher[@]}" eval "${common[@]}" --out "$root/tuned" --adapter "$root/train/$step" --split "$split" --k "$k"
python -m geometry_ppo compare "$root/base" "$root/tuned" --out "$root/comparison.json"
echo "Report: $root/comparison.json"
