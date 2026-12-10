#!/bin/bash
# v4: continue v3@2300. Part 2 first: all rule-timed negotiations plus neg_D (histories that passed on acceptable offers, trained only on
# rule-consistent turns via train_steps; seller prices in words only; tighter budgets), buyer texts scrubbed for the judge. Part 1 margin: episodes simulated behind the
# test's policy-domain interfaces with the split-A procedure guides (syn_T2, x2), plus replay. The first unguided batch (syn_T) is left
# out: in the pilot it taught Haiku's pauses and extra filters (Lakeside Cowork must-call 51.5% -> 37.6%).
#   v4.sh <uuid,uuid,...>
set -eu
GPUS=$1; cd ~/tool-agent; export PATH=$HOME/tool-agent/.venv/bin:$PATH
E=/tmp/tool-agent/ep; mkdir -p $E
python code/synth/ground_filter.py --inp data/episodes/syn_T2.jsonl --out $E/syn_T2_g.jsonl
cat $E/syn_T2_g.jsonl $E/syn_T2_g.jsonl > $E/syn_T2_x2.jsonl
# buyer texts the response judge rejects (order claims, the target restated, counters at the target): scrub_claims.py
for f in data/episodes/neg_D data/episodes/neg_D2 data/episodes/neg_A_rs $E/neg_L1_s; do
    python code/synth/scrub_claims.py --inp $f.jsonl --out $E/$(basename $f)_c.jsonl
done
sub() {   # sub <in> <out> <fraction>: build_sft weights scale the loss, not the sampling
    python -c "import random,sys; r=random.Random(4); sys.stdout.writelines(l for l in open('$1') if r.random() < $3)" > $2
}
for f in syn_L1_g syn_A_L1_g syn_A_g bfcl_txt_r bfcl_new_A_r sub_apigen_r sub_toolace_r sub_when2call_r sub_xlam_r sub_irrel_r; do
    sub $E/$f.jsonl $E/${f}_v4.jsonl 0.35
done
python code/data/build_sft.py --out /tmp/tool-agent/sft/v4 --workers 32 --w-must 3.0 --inputs \
    $E/neg_D_c.jsonl:1.0 $E/neg_D2_c.jsonl:1.0 $E/neg_A_rs_c.jsonl:1.0 $E/neg_L1_s_c.jsonl:1.0 \
    $E/syn_T2_x2.jsonl:1.0 $E/syn_L1_g_v4.jsonl:1.0 $E/syn_A_L1_g_v4.jsonl:1.0 $E/syn_A_g_v4.jsonl:1.0 \
    $E/bfcl_txt_r_v4.jsonl:1.0 $E/bfcl_new_A_r_v4.jsonl:1.0 $E/sub_apigen_r_v4.jsonl:1.0 \
    $E/sub_toolace_r_v4.jsonl:0.5 $E/sub_when2call_r_v4.jsonl:0.3 $E/sub_xlam_r_v4.jsonl:0.3 $E/sub_irrel_r_v4.jsonl:0.3
bash code/train/launch.sh v4 $GPUS /tmp/tool-agent/sft/v4 --init-adapter runs/v3/ckpt-002300 --epochs 1 --lr 1e-4 --n-saves 4 --lora-bf16
