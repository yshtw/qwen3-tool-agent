#!/bin/bash
# Print UUIDs of idle bf16-capable GPUs (no compute process, < 200 MiB used, compute capability >= 8.0), one per line.
#   idle_gpus.sh [N]   -> at most N of them
N=${1:-99}
busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
nvidia-smi --query-gpu=uuid,memory.used,compute_cap --format=csv,noheader,nounits | while IFS=', ' read -r uuid used cap; do
  if [[ ${used%.*} -lt 200 ]] && ! grep -q "$uuid" <<<"$busy" && [[ ${cap%%.*} -ge 8 ]]; then echo "$uuid"; fi
done | head -n "$N"
