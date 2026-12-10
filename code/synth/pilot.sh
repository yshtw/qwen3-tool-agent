#!/bin/bash
# Claude teacher pilots: small runs of each synthesis script to measure quality and $ per episode.
cd ~/tool-agent
set -a; . ./.env; set +a
export TEACHER_MODEL=claude-haiku-5-5 PATH=$HOME/tool-agent/.venv/bin:$PATH
mkdir -p data/pilot logs/pilot
(python code/synth/domains.py --seeds code/synth/domain_seeds.json --out data/pilot/domains.jsonl --n 3 --seed 7 --concurrency 3 &&
 python code/synth/sim_domains.py --domains data/pilot/domains.jsonl --out data/pilot/syn.jsonl --per-domain 4 --concurrency 8) > logs/pilot/domains.log 2>&1 &
python code/synth/sim_negotiation.py --products data/synth/products.jsonl --protocol code/synth/neg_protocol.json --out data/pilot/neg.jsonl --n 20 --concurrency 10 > logs/pilot/neg.log 2>&1 &
python code/synth/sim_bfcl.py --out data/pilot/bfcl_new.jsonl --n 10 --concurrency 5 > logs/pilot/bfcl.log 2>&1 &
wait
echo PILOT_DONE
