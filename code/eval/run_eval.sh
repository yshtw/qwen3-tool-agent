#!/bin/bash
# Official generate + score for one adapter on one GPU (selected by UUID).
#   run_eval.sh <adapter_dir> <gpu_uuid> <tag> [tools|neg|both] [judge]
set -euo pipefail
ADAPTER=$(readlink -f "$1"); GPU=$2; TAG=$3; WHAT=${4:-both}; JUDGE=${5:-}
ROOT=$HOME/tool-agent; PACK=$ROOT/bench; OUT=$ROOT/preds/$TAG; MERGE=/tmp/tool-agent/merged/$TAG
PY=$ROOT/.venv/bin/python
mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU PATH=$ROOT/.venv/bin:$PATH   # vLLM JIT-builds FlashInfer kernels with ninja
cd "$PACK"
$PY -c "import torch; print('eval on', torch.cuda.get_device_name(0), '$GPU', flush=True)"
if [[ $WHAT == tools || $WHAT == both ]]; then
  $PY eval.py generate --data data/public_test.jsonl.gz --out "$OUT/tools.jsonl" --adapter "$ADAPTER" --merge-dir "$MERGE" --gpu-util 0.80
  $PY eval.py score --data data/public_test.jsonl.gz --pred "$OUT/tools.jsonl" --out "$OUT/tools_report.json" \
      --steps-out "$OUT/tools_steps.jsonl" > "$OUT/tools_score.txt"
  $PY "$ROOT/code/eval/analyze_tools.py" --pred "$OUT/tools.jsonl" --steps "$OUT/tools_steps.jsonl" --out "$OUT/tools_analysis" > "$OUT/tools_analysis.txt"
fi
if [[ $WHAT == neg || $WHAT == both ]]; then
  $PY eval.py generate --data data/public_test_negotiation.jsonl.gz --out "$OUT/neg.jsonl" --adapter "$ADAPTER" --merge-dir "$MERGE" --gpu-util 0.80
  $PY eval.py score --data data/public_test_negotiation.jsonl.gz --pred "$OUT/neg.jsonl" --out "$OUT/neg_report.json" > "$OUT/neg_score.txt"
  if [[ $JUDGE == judge ]]; then
    $PY eval.py judge build --data data/public_test_negotiation.jsonl.gz --pred "$OUT/neg.jsonl" --out "$OUT/judge_requests.jsonl"
    $PY eval.py judge run --requests "$OUT/judge_requests.jsonl" --out "$OUT/judgments.jsonl" --gpu-util 0.80
    $PY eval.py score --data data/public_test_negotiation.jsonl.gz --pred "$OUT/neg.jsonl" --judgments "$OUT/judgments.jsonl" \
        --out "$OUT/neg_report_judged.json" > "$OUT/neg_score_judged.txt"
  fi
fi
echo EVAL_DONE "$TAG"
