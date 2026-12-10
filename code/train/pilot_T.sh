#!/bin/bash
# Pilot: how much does in-domain data move the student? v3@2300 + the first 205 episodes simulated behind 5 of the 18 test
# policy-domain interfaces (x3) + 12% of v3's inputs as replay. Compare must-call accuracy on those 5 domains against the other 13.
#   pilot_T.sh <train uuids> <eval uuid>
set -eu
GPUS=$1; EVAL_GPU=$2; cd ~/tool-agent; export PATH=$HOME/tool-agent/.venv/bin:$PATH
E=/tmp/tool-agent/ep
python code/synth/ground_filter.py --inp data/episodes/syn_T.jsonl --out $E/syn_T205_g.jsonl
cat $E/syn_T205_g.jsonl $E/syn_T205_g.jsonl $E/syn_T205_g.jsonl > $E/syn_T205_x3.jsonl
sub() { python -c "import random,sys; r=random.Random(5); sys.stdout.writelines(l for l in open('$1') if r.random() < $3)" > $2; }
for f in neg_L1_s syn_L1_g syn_A_L1_g syn_A_g bfcl_txt_r bfcl_new_A_r sub_apigen_r sub_toolace_r sub_when2call_r sub_xlam_r sub_irrel_r; do
    sub $E/$f.jsonl $E/${f}_p.jsonl 0.12
done
sub data/episodes/neg_A_rs.jsonl $E/neg_A_rs_p.jsonl 0.12
python code/data/build_sft.py --out /tmp/tool-agent/sft/pT --workers 32 --w-must 3.0 --inputs \
    $E/syn_T205_x3.jsonl:1.0 $E/neg_A_rs_p.jsonl:1.0 $E/neg_L1_s_p.jsonl:1.0 $E/syn_L1_g_p.jsonl:1.0 $E/syn_A_L1_g_p.jsonl:1.0 \
    $E/syn_A_g_p.jsonl:1.0 $E/bfcl_txt_r_p.jsonl:1.0 $E/bfcl_new_A_r_p.jsonl:1.0 $E/sub_apigen_r_p.jsonl:1.0 \
    $E/sub_toolace_r_p.jsonl:0.5 $E/sub_when2call_r_p.jsonl:0.3 $E/sub_xlam_r_p.jsonl:0.3 $E/sub_irrel_r_p.jsonl:0.3
bash code/train/launch.sh pT $GPUS /tmp/tool-agent/sft/pT --init-adapter runs/v3/ckpt-002300 --epochs 1 --lr 1e-4 --n-saves 1 --lora-bf16
sleep 30
while tmux has-session -t ta_pT 2>/dev/null; do sleep 60; done     # launch.sh trains in its own tmux session
until [ -f preds/v3_2300/judge.done ]; do sleep 60; done      # the eval card runs the v3 judge first
C=$(ls -d runs/pT/ckpt-* | tail -1)
bash code/eval/run_eval.sh $C $EVAL_GPU pT tools > logs/eval_pT.log 2>&1
echo PILOT_DONE
