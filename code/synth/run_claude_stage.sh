#!/bin/bash
# One stage of Claude-teacher synthesis (API only, no GPU); every call is tagged in the $ ledger by script.
#   run_claude_stage.sh <stage> <n_domains> <per_domain> <n_neg> <n_bfcl>
set -u
STAGE=$1; ND=$2; PD=$3; NN=$4; NB=$5
cd ~/tool-agent
set -a; . ./.env; set +a
export TEACHER_MODEL=claude-haiku-5-5 PATH=$HOME/tool-agent/.venv/bin:$PATH
mkdir -p data/synth data/episodes logs/claude
(CLAUDE_TAG=domains python code/synth/domains.py --seeds code/synth/domain_seeds.json --out data/synth/domains_$STAGE.jsonl --n $ND --seed 11 --concurrency 12 &&
 CLAUDE_TAG=syn python code/synth/sim_domains.py --domains data/synth/domains_$STAGE.jsonl --out data/episodes/syn_$STAGE.jsonl --per-domain $PD --concurrency 16) > logs/claude/domains_$STAGE.log 2>&1 &
CLAUDE_TAG=neg python code/synth/sim_negotiation.py --products data/synth/products.jsonl --protocol code/synth/neg_protocol.json --out data/episodes/neg_$STAGE.jsonl --n $NN --seed 2 --concurrency 16 > logs/claude/neg_$STAGE.log 2>&1 &
CLAUDE_TAG=bfcl python code/synth/sim_bfcl.py --out data/episodes/bfcl_new_$STAGE.jsonl --n $NB --seed 3 --concurrency 12 > logs/claude/bfcl_$STAGE.log 2>&1 &
wait
echo "STAGE_DONE $STAGE $(date)"
