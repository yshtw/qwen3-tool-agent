#!/bin/bash
# v3: continue v2@3278 on the clean mix: rule-timed negotiations with no target/budget leaks, synthetic domains cut at the first
# made-up id (ground_filter.py), old data as replay at lower weight.  v3.sh <uuid,uuid,...>
set -eu
GPUS=$1; cd ~/tool-agent; export PATH=$HOME/tool-agent/.venv/bin:$PATH
E=/tmp/tool-agent/ep; mkdir -p $E
cat data/episodes/neg_L1.jsonl data/episodes/neg_L1b.jsonl > $E/neg_L1_all.jsonl
python code/synth/scrub_neg.py --inp $E/neg_L1_all.jsonl --out $E/neg_L1_s.jsonl
for f in syn_A syn_L1 syn_A_L1; do
    python code/synth/ground_filter.py --inp data/episodes/$f.jsonl --out $E/${f}_g.jsonl
done
# replay: old sources subsampled (build_sft weights scale the loss, not the sampling)
for f in bfcl_txt:0.5 bfcl_new_A:0.6 sub_apigen:0.3 sub_toolace:0.2 sub_when2call:0.2 sub_xlam:0.15 sub_irrel:0.2; do
    n=${f%%:*}; p=${f##*:}
    python -c "import random,sys; r=random.Random(3); sys.stdout.writelines(l for l in open('data/episodes/$n.jsonl') if r.random() < $p)" > $E/${n}_r.jsonl
done
python code/data/build_sft.py --out /tmp/tool-agent/sft/v3 --workers 32 --w-must 3.0 --inputs \
    data/episodes/neg_A_rs.jsonl:1.0 $E/neg_L1_s.jsonl:1.0 $E/syn_L1_g.jsonl:1.0 $E/syn_A_L1_g.jsonl:1.0 $E/syn_A_g.jsonl:1.0 \
    $E/bfcl_txt_r.jsonl:1.0 $E/bfcl_new_A_r.jsonl:1.0 $E/sub_apigen_r.jsonl:1.0 $E/sub_toolace_r.jsonl:0.5 \
    $E/sub_when2call_r.jsonl:0.3 $E/sub_xlam_r.jsonl:0.3 $E/sub_irrel_r.jsonl:0.3
bash code/train/launch.sh v3 $GPUS /tmp/tool-agent/sft/v3 --init-adapter runs/v2/ckpt-003278 --epochs 1 --lr 1e-4 --n-saves 4 --lora-bf16
