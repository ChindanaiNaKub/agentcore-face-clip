#!/usr/bin/env bash
# Run the steps in demo.md without typing them by hand.
#   ./demo.sh              all steps in demo order (step 4 is billed)
#   ./demo.sh local        steps 1, 2, 2b (no AWS, ~25 min)
#   ./demo.sh cloud        steps 3, 4 (needs `aws login`)
#   ./demo.sh 1 2          selected steps, in the order given
#   ./demo.sh --dry-run    print commands, run nothing
set -euo pipefail
cd "$(dirname "$0")"

DRY_RUN=false
steps=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=true ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) steps+=("$arg") ;;
  esac
done
(( ${#steps[@]} )) || steps=(all)

export INSIGHTFACE_ROOT="${INSIGHTFACE_ROOT:-$HOME/.cache/ncnx/insightface}"
PY=.venv/bin/python
SOURCE=testdata/prab.jpeg
REGION=ap-southeast-2
RUNTIME_NAME=ncnx_default_face_insert_agent

[[ -x $PY ]] || { echo "missing $PY: run uv sync first" >&2; exit 1; }

runtime_arn() {
  command -v agentcore >/dev/null || { echo "missing agentcore: npm install -g @aws/agentcore" >&2; exit 1; }
  agentcore runtime list --region "$REGION" --json |
    "$PY" -c 'import json,sys; print(next((r["agentRuntimeArn"] for r in json.load(sys.stdin)["agentRuntimes"] if r["agentRuntimeName"] == sys.argv[1]), ""))' "$RUNTIME_NAME"
}

need_runtime() {
  local arn
  arn=$(runtime_arn)
  [[ -n $arn ]] || { echo "runtime $RUNTIME_NAME not found: run agentcore deploy --region $REGION" >&2; exit 1; }
  printf '%s' "$arn"
}

run() {
  printf '\n\033[1m==> %s\033[0m\n' "$*"
  if $DRY_RUN; then return 0; fi
  local t=$SECONDS
  "$@"
  printf '    done in %ds\n' $((SECONDS - t))
}

have() { [[ -f $1 ]] || { echo "missing input: $1" >&2; exit 1; }; }

step_1() {
  have testdata/downloads/lamine_yamal_reference.mp4
  run "$PY" scripts/face_swap.py testdata/downloads/lamine_yamal_reference.mp4 --analyze
}

step_2() {
  have "$SOURCE" testdata/downloads/lamine_yamal_reference.mp4
  run "$PY" scripts/face_swap.py "$SOURCE" testdata/downloads/lamine_yamal_reference.mp4 \
    --all --compare --out out/demo_prab_lamine_local.mp4
}

step_2b() {
  have "$SOURCE" testdata/downloads/tears_of_steel_demo.mp4
  run "$PY" scripts/face_swap.py "$SOURCE" testdata/downloads/tears_of_steel_demo.mp4 \
    --all --compare --out out/demo_prab_tos_all.mp4
  run "$PY" scripts/face_swap.py "$SOURCE" testdata/downloads/tears_of_steel_demo.mp4 \
    --face-id face_0001 --compare --out out/demo_prab_tos_one.mp4
}

step_3() {
  local arn
  arn=$(need_runtime)
  run agentcore runtime endpoint get --id "${arn##*/}" --qualifier production --region "$REGION" --json
}

step_4() {
  have "$SOURCE" testdata/downloads/lamine_yamal_75f.mp4
  local arn
  arn=$(need_runtime)
  # agentcore invoke sends the payload inline, so the clip goes through this script.
  run "$PY" scripts/invoke_deployed.py "$arn" "$SOURCE" \
    testdata/downloads/lamine_yamal_75f.mp4 \
    --all --compare --region "$REGION" --endpoint production \
    --out out/agentcore-demo/demo_prab_lamine_awsagentcoreruntime.mp4
}

for s in "${steps[@]}"; do
  case "$s" in
    all) step_1; step_2; step_2b; step_3; step_4 ;;
    local) step_1; step_2; step_2b ;;
    cloud) step_3; step_4 ;;
    1|2|2b|3|4) "step_$s" ;;
    *) echo "unknown step: $s (use 1, 2, 2b, 3, 4, all, local, cloud)" >&2; exit 2 ;;
  esac
done
