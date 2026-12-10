#!/bin/bash
# v2: a new adapter on all first-round data (public corpora subsampled, BFCL with teacher-written replies, new BFCL episodes,
# policy domains A, Neg-A). 1.5 epochs planned; v3 continues from ckpt-003278 (1.25 epochs).
#   v2.sh <uuid,uuid,...>
set -eu
GPUS=$1; cd ~/tool-agent; export PATH=$HOME/tool-agent/.venv/bin:$PATH
D=data/episodes
python code/data/build_sft.py --out /tmp/tool-agent/sft/v2 --w-must 3.0 --workers 40 --inputs \
    $D/bfcl_txt.jsonl:1.0 $D/bfcl_new_A.jsonl:1.0 $D/syn_A.jsonl:1.0 $D/neg_A.jsonl:2.0 $D/sub_apigen.jsonl:1.0 \
    $D/sub_toolace.jsonl:0.5 $D/sub_when2call.jsonl:0.3 $D/sub_xlam.jsonl:0.3 $D/sub_irrel.jsonl:0.3
bash code/train/launch.sh v2 $GPUS /tmp/tool-agent/sft/v2 --epochs 1.5 --lora-bf16 --n-saves 6
