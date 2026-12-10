#!/bin/bash
# Evaluate each new checkpoint of a run as it appears (one at a time, on one GPU).  eval_watch.sh <run> <gpu_uuid> [tools|neg|both]
RUN=$1; GPU=$2; WHAT=${3:-both}
cd ~/tool-agent
while true; do
  for c in runs/$RUN/ckpt-*; do
    [ -f "$c/adapter_config.json" ] || continue
    tag=${RUN}_$(basename $c | sed 's/ckpt-0*//')
    [ -f preds/$tag/.done ] && continue
    sleep 30   # let save_pretrained finish writing
    bash code/eval/run_eval.sh "$c" "$GPU" "$tag" "$WHAT" > logs/eval_$tag.log 2>&1 && touch preds/$tag/.done
    echo "$(date) evaluated $tag: $(grep -m1 HEADLINE preds/$tag/tools_score.txt 2>/dev/null)"
  done
  [ -f runs/$RUN/ckpt-final.marker ] && break
  tmux has-session -t ta_$RUN 2>/dev/null || { sleep 60; ls runs/$RUN/ckpt-* >/dev/null 2>&1 && [ "$(ls -d runs/$RUN/ckpt-* | wc -l)" = "$(ls preds | grep -c "^${RUN}_")" ] && break; }
  sleep 120
done
