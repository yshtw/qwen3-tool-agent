#!/bin/bash
# Simulation on the two local Qwen3-8B replicas (ports 8101, 8102): rule-timed negotiation plus a second scenario round on domains_A;
# new GPT-designed domains (domains_$STAGE) are simulated once domains.py finishes.
#   run_sim8b.sh <stage> <per_domain> <n_neg>
set -u
STAGE=$1; PD=$2; NN=$3
cd ~/tool-agent
export TEACHER_URLS=http://localhost:8101/v1,http://localhost:8102/v1 TEACHER_MODEL=Qwen/Qwen3-8B PATH=$HOME/tool-agent/.venv/bin:$PATH
until curl -sf localhost:8101/health >/dev/null && curl -sf localhost:8102/health >/dev/null; do sleep 10; done
python code/synth/sim_negotiation.py --products data/synth/products.jsonl --protocol code/synth/neg_protocol.json --policy \
    --out data/episodes/neg_$STAGE.jsonl --n $NN --seed 5 --concurrency 24 > logs/local/neg_$STAGE.log 2>&1 &
python code/synth/sim_domains.py --domains data/synth/domains_A.jsonl --out data/episodes/syn_A_$STAGE.jsonl --per-domain $PD \
    --round $STAGE --concurrency 16 > logs/local/synA_$STAGE.log 2>&1 &
(until grep -q DOM_DONE logs/local/domains_$STAGE.log; do sleep 30; done
 python code/synth/sim_domains.py --domains data/synth/domains_$STAGE.jsonl --out data/episodes/syn_$STAGE.jsonl --per-domain $PD \
    --concurrency 16) > logs/local/syn_$STAGE.log 2>&1 &
wait
echo "STAGE_DONE $STAGE $(date)"
