#!/bin/bash
# Public datasets and repositories used to build the training data (run from the project root).
set -u
D=datasets; mkdir -p $D logs
HF="uvx --from huggingface_hub hf download --repo-type dataset"
for r in Salesforce/APIGen-MT-5k Salesforce/xlam-function-calling-60k Team-ACE/ToolACE nvidia/When2Call MadeAgents/xlam-irrelevance-7.5k; do
  $HF $r --local-dir $D/$(echo $r | tr / _) > logs/ds_$(echo $r | tr / _).log 2>&1 && echo "OK $r" || echo "FAIL $r (gated: accept its terms on the Hub first)"
done
# product pool for the negotiation simulator (the test catalog is drawn from this category)
$HF McAuley-Lab/Amazon-Reviews-2023 --include "raw/meta_categories/meta_Beauty_and_Personal_Care.jsonl" --local-dir $D/amazon2023 \
  > logs/ds_amazon.log 2>&1 && echo "OK amazon" || echo "FAIL amazon"
# BFCL v4 data and its executable API classes (revision used: 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8)
test -d gorilla || git clone -q https://github.com/ShishirPatil/gorilla.git && (cd gorilla && git checkout -q 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8) && echo "OK gorilla"
# the evaluation harness (eval.py, eval/, data/) must sit at ./bench
test -f bench/eval.py && echo "OK bench" || echo "MISSING bench/ (the evaluation harness)"
