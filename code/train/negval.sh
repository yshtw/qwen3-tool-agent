#!/bin/bash
# Quick check that the 0.6B model can learn the persona-aware accept rule: continue v2@3278 on the re-timed negotiations
# (plus a little old data), then score the negotiation set only.  negval.sh <gpu_uuid>
set -eu
GPU=$1; cd ~/tool-agent; export PATH=$HOME/tool-agent/.venv/bin:$PATH
until [ -s data/episodes/neg_A_rt.jsonl ] && [ -s preds/v2_3278/neg_score_judged.txt ]; do sleep 30; done
mkdir -p /tmp/tool-agent/ep
shuf -n 300 --random-source=<(yes) data/episodes/syn_A.jsonl > /tmp/tool-agent/ep/syn_mini.jsonl
shuf -n 200 --random-source=<(yes) data/episodes/bfcl_txt.jsonl > /tmp/tool-agent/ep/bfcl_mini.jsonl
python code/data/build_sft.py --out /tmp/tool-agent/sft/negval --inputs data/episodes/neg_A_rt.jsonl:1.0 \
    /tmp/tool-agent/ep/syn_mini.jsonl:1.0 /tmp/tool-agent/ep/bfcl_mini.jsonl:1.0 --w-must 3.0 --workers 16
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU torchrun --nproc_per_node 1 --master_port 29877 code/train/train_sft.py \
    --data /tmp/tool-agent/sft/negval --out runs/negval --init-adapter runs/v2/ckpt-003278 --epochs 1 --lr 1e-4 --n-saves 1 --lora-bf16
CK=$(ls -d runs/negval/ckpt-* | tail -1)
bash code/eval/run_eval.sh $CK $GPU negval neg
echo NEGVAL_DONE
