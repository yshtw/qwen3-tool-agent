#!/bin/bash
# v5: continue v4@2362 on counterfactual buyer turns (cf_negotiation.py: the same history with only the target or budget changed so the
# accept rule flips; one trained turn each, the two directions balanced), plus 30% replay of the v4 mix to hold Part 1.
#   v5.sh <uuid,uuid,...>
set -eu
GPUS=$1; cd ~/tool-agent; export PATH=$HOME/tool-agent/.venv/bin:$PATH
E=/tmp/tool-agent/ep
python code/synth/cf_negotiation.py --inp $E/neg_D_c.jsonl $E/neg_D2_c.jsonl $E/neg_A_rs_c.jsonl $E/neg_L1_s_c.jsonl \
    --out $E/neg_cf_bal.jsonl --per-episode 3 --balance 1.2
sub() {
    python -c "import random,sys; r=random.Random(5); sys.stdout.writelines(l for l in open('$1') if r.random() < $3)" > $2
}
for f in neg_D_c neg_D2_c neg_A_rs_c neg_L1_s_c syn_T2_x2 syn_L1_g_v4 syn_A_L1_g_v4 syn_A_g_v4 bfcl_txt_r_v4 bfcl_new_A_r_v4 sub_apigen_r_v4 \
         sub_toolace_r_v4 sub_when2call_r_v4 sub_xlam_r_v4 sub_irrel_r_v4; do
    sub $E/$f.jsonl $E/${f}_v5.jsonl 0.3
done
python code/data/build_sft.py --out /tmp/tool-agent/sft/v5 --workers 32 --w-must 3.0 --inputs \
    $E/neg_cf_bal.jsonl:1.0 $E/neg_D_c_v5.jsonl:1.0 $E/neg_D2_c_v5.jsonl:1.0 $E/neg_A_rs_c_v5.jsonl:1.0 $E/neg_L1_s_c_v5.jsonl:1.0 \
    $E/syn_T2_x2_v5.jsonl:1.0 $E/syn_L1_g_v4_v5.jsonl:1.0 $E/syn_A_L1_g_v4_v5.jsonl:1.0 $E/syn_A_g_v4_v5.jsonl:1.0 \
    $E/bfcl_txt_r_v4_v5.jsonl:1.0 $E/bfcl_new_A_r_v4_v5.jsonl:1.0 $E/sub_apigen_r_v4_v5.jsonl:1.0 \
    $E/sub_toolace_r_v4_v5.jsonl:0.5 $E/sub_when2call_r_v4_v5.jsonl:0.3 $E/sub_xlam_r_v4_v5.jsonl:0.3 $E/sub_irrel_r_v4_v5.jsonl:0.3
bash code/train/launch.sh v5 $GPUS /tmp/tool-agent/sft/v5 --init-adapter runs/v4/ckpt-002362 --epochs 1 --lr 5e-5 --n-saves 3 --lora-bf16
