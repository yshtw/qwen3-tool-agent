#!/bin/bash
# DDP SFT on the given GPU UUIDs in a tmux session.  launch.sh <tag> <uuid,uuid,...> <data_dir> [extra train_sft.py args]
set -eu
TAG=$1; GPUS=$2; DATA=$3; shift 3
cd ~/tool-agent
NP=$(tr ',' '\n' <<< "$GPUS" | wc -l)
tmux new -d -s ta_$TAG "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS PATH=$HOME/tool-agent/.venv/bin:\$PATH \
  torchrun --nproc_per_node $NP --master_port $((29500 + RANDOM % 400)) code/train/train_sft.py --data $DATA --out runs/$TAG $* \
  > logs/train_$TAG.log 2>&1"
echo "started ta_$TAG on $NP GPUs"
