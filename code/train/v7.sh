#!/bin/bash
# v7 (= v6 with 40% of the wait-ending relabels): continue v5@1324 with the negotiations relabelled by the learned accept policy (neg_timing_model.py, fit on public split A only),
# in place of the rule-timed ones, plus 30% replay of the Part 1 mix.
#   v6.sh <uuid,uuid,...>
set -eu
GPUS=$1; cd ~/tool-agent; export PATH=$HOME/tool-agent/.venv/bin:$PATH
E=/tmp/tool-agent/ep
python code/data/build_sft.py --out /tmp/tool-agent/sft/v7 --workers 32 --w-must 3.0 --inputs \
    $E/neg_g2.jsonl:1.0 \
    $E/syn_T2_x2_v5.jsonl:1.0 $E/syn_L1_g_v4_v5.jsonl:1.0 $E/syn_A_L1_g_v4_v5.jsonl:1.0 $E/syn_A_g_v4_v5.jsonl:1.0 \
    $E/bfcl_txt_r_v4_v5.jsonl:1.0 $E/bfcl_new_A_r_v4_v5.jsonl:1.0 $E/sub_apigen_r_v4_v5.jsonl:1.0 \
    $E/sub_toolace_r_v4_v5.jsonl:0.5 $E/sub_when2call_r_v4_v5.jsonl:0.3 $E/sub_xlam_r_v4_v5.jsonl:0.3 $E/sub_irrel_r_v4_v5.jsonl:0.3
bash code/train/launch.sh v7 $GPUS /tmp/tool-agent/sft/v7 --init-adapter runs/v5/ckpt-001324 --epochs 1 --lr 5e-5 --n-saves 3 --lora-bf16
