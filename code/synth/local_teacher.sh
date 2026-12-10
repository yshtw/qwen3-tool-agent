#!/bin/bash
# Local teacher: one vLLM replica over the given UUIDs (TP=$TP, default 2); MODEL defaults to Qwen3.8-27B-FP8.
#   MODEL=Qwen/Qwen3-8B PARSER=hermes TP=1 MAX_LEN=16384 local_teacher.sh 8103 <uuid>
#   TP=4 local_teacher.sh <port> <uuid,uuid,...>
ROOT=$HOME/tool-agent; cd $ROOT
export PATH=$ROOT/.venv/bin:$PATH HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 VLLM_USE_DEEP_GEMM=0
MM=${MM_FLAG-default}; [ "$MM" = default ] && MM=--limit-mm-per-prompt={\"image\":0,\"video\":0}
nvidia-smi --query-gpu=index,name,uuid --format=csv,noheader -i $2
exec vllm serve ${MODEL:-Qwen/Qwen3.8-27B-FP8} --port $1 --tensor-parallel-size ${TP:-2} --max-model-len ${MAX_LEN:-32768} --gpu-memory-utilization ${GPU_UTIL:-0.90} \
  --max-num-seqs ${MAX_SEQS:-128} --gdn-prefill-backend triton --enable-auto-tool-choice --tool-call-parser ${PARSER:-qwen3_coder} --reasoning-parser qwen3 \
  --enable-prefix-caching $MM ${EXTRA:-}
