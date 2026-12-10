#!/bin/bash
# One stage of synthesis against the local teacher replicas (local_teacher.sh on port 8101).
#   run_local_stage.sh <stage> <n_new_domains> <per_domain> <n_neg>
set -u
STAGE=$1; ND=$2; PD=$3; NN=$4
cd ~/tool-agent
export TEACHER_URLS=http://localhost:8101/v1 TEACHER_MODEL=Qwen/Qwen3.8-27B-FP8 PATH=$HOME/tool-agent/.venv/bin:$PATH
mkdir -p data/synth data/episodes logs/local
python code/synth/relabel_neg.py --inp data/episodes/neg_A.jsonl --out data/episodes/neg_A_rt.jsonl --concurrency 64 > logs/local/relabel_A.log 2>&1
python code/synth/sim_negotiation.py --products data/synth/products.jsonl --protocol code/synth/neg_protocol.json --policy \
    --out data/episodes/neg_$STAGE.jsonl --n $NN --seed 5 --concurrency 48 > logs/local/neg_$STAGE.log 2>&1 &
python code/synth/sim_domains.py --domains data/synth/domains_A.jsonl --out data/episodes/syn_A_$STAGE.jsonl --per-domain $PD \
    --round $STAGE --concurrency 40 > logs/local/synA_$STAGE.log 2>&1 &
(python code/synth/domains.py --seeds code/synth/domain_seeds.json --out data/synth/domains_$STAGE.jsonl --n $ND --seed 23 \
    --exclude data/synth/domains_A.jsonl --tag $STAGE --concurrency 24 &&
 python code/synth/sim_domains.py --domains data/synth/domains_$STAGE.jsonl --out data/episodes/syn_$STAGE.jsonl --per-domain $PD \
    --concurrency 40) > logs/local/domains_$STAGE.log 2>&1 &
wait
echo "STAGE_DONE $STAGE $(date)"
