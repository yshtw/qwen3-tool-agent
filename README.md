# Tool-Calling Agent on a 0.6B Base Model

One LoRA adapter on **Qwen3-0.6B-Base** that does two jobs:

- **Multi-turn function calling.** Given a tool list and a conversation, it decides at every step which tool to call and with which
  arguments, or that it should answer in plain text.
- **Buyer negotiation.** As the buyer in a price negotiation, it counters, waits, and places an order (a tool call) at the
  seller's standing offer.

No training set was available, so all data was built for this project:

- public tool-calling corpora converted to one message format;
- new multi-turn episodes on BFCL's executable APIs;
- simulated customer-service domains with executable tools;
- simulated negotiations.

The teachers were GPT, Claude (Haiku) and Qwen3-8B served locally with vLLM.

## Results

Evaluation set: 13,021 tool-calling steps in 1,325 conversations, and 2,607 negotiations (8,988 buyer turns). Scoring is
teacher-forced: at each step the model sees the gold conversation so far and writes the next assistant message.

The headline is a weighted step accuracy. A step right after a tool result, whose gold answer is a call, weighs ×10. These are 25%
of the steps but 77% of the weight.

| | Qwen3-0.6B-Base | This adapter |
|---|---|---|
| Tool calling: weighted step accuracy | 1.7 % | **79.4 %** |
| ... on the held-out half (never used for tuning) | 1.7 % | 79.5 % |
| ... must-call steps (BFCL APIs / policy domains / retail) | 0 / 0 / 0 % | 84.5 / 71.0 / 87.9 % |
| Negotiation: valid orders | – (1 order) | 99.8 % |
| Negotiation: replies accepted by an LLM judge (Qwen3-8B) | – | 99.6 % |
| Negotiation: deals closed | 0.04 % | 93.6 % |
| Negotiation: deal price relative to the reference buyer | – | 1.016 |

The base checkpoint scores near zero for a format reason. The 25 chat-control tokens (`<|im_end|>`, `<tool_call>`, ...) are one
untrained vector in it, so it can neither open a tool call nor stop: 93 % of its replies run to the 1,024-token cap. The adapter
trains those embedding rows along with LoRA.

![learning curve](assets/learning_curve.png)

*Every saved checkpoint along the training lineage, scored on the full evaluation set. Each stage continues from the previous one.*

![deal price vs deal volume](assets/price_volume.png)

*Negotiation trade-off. Because histories are fixed, price and volume depend on a single decision: accept the current offer, or
wait.*

## Method

- **One example per assistant message.** The prompt is rendered exactly as at evaluation time, with the tool list in effect at
  that step and an empty `<think>` block. The loss covers only the target message plus `<|im_end|>`. Steps are not packed into one
  sequence: the current step's prompt differs from how earlier turns are rendered.
- **Trainable control-token rows.** peft's `trainable_token_indices` trains the rows for the 25 added tokens. They are initialized
  from the mean embedding of each token's name, and their learning rate is 3× the LoRA rate.
- **Must-call weighting.** Steps that must continue calling after a tool result get a loss weight of 3.
- **Real tool results everywhere.**
  - BFCL gold calls are executed in BFCL's own Python API classes.
  - Synthetic domains run teacher-written, auto-tested Python implementations.
  - One call per assistant message, each followed by its result.
- **Filters.**
  - Cut an episode at the first call whose id-like argument never appeared earlier, so the student never learns to invent ids.
  - Splice out "shall I proceed?" pauses in domains that do not confirm before writes.
  - Normalize optional arguments to each tool's habit.
  - Rewrite buyer texts the judge would reject: a claimed order, a leaked target price, or a counter exactly at the target.
- **Negotiation timing.**
  - An explicit, persona-aware accept rule labels when to order.
  - Off-policy histories (the buyer already passed on acceptable offers) teach it to accept late.
  - Counterfactual pairs that differ only in the private target or budget teach the price comparison itself.
- **Staged continued SFT with replay.** Four stages, each aimed at the largest remaining error. Learning rate 2e-4 → 1e-4 →
  1e-4 → 5e-5.

| | |
|---|---|
| LoRA | r = 64, α = 128, dropout 0.05, on q/k/v/o/gate/up/down (40.4M trainable parameters, 6.3 %) |
| Optimizer | AdamW, 3 % warm-up, cosine decay to 10 %, no weight decay |
| Batch | token-budget batches, 32,768 tokens per GPU per step, DDP on 2–4 × 24 GB GPUs, bf16, gradient checkpointing |
| Training | 9,264 optimizer steps over four stages, about 15 h wall time |

## Data sources

| Source | Use |
|---|---|
| [BFCL v4 multi-turn](https://github.com/ShishirPatil/gorilla) | gold calls executed in BFCL's API classes; new episodes on the same APIs |
| [Salesforce/APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) | multi-turn retail/airline dialogues with policies |
| [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | diverse synthetic APIs |
| [nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call) | when not to call: ask for information, or decline |
| [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | single-turn calls |
| [MadeAgents/xlam-irrelevance-7.5k](https://huggingface.co/datasets/MadeAgents/xlam-irrelevance-7.5k) | no tool fits |
| [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) | product pool for the negotiation simulator |
| synthetic | 169 new policy-governed organizations; environments behind 18 assistant interfaces; 7,000+ negotiations |

No evaluation item (dialogue, tool result or gold answer) is used as training data. The 18 evaluated assistants' system prompts
and tool schemas are reused as interfaces, with new databases, users and tool code behind them. Aggregate statistics from one half
of the evaluation conversations shaped the procedure guides; the other half is held out (79.5 % on it).

## Repository layout

```
code/
├── setup_env.sh, requirements.txt, get_data.sh
├── common/render.py      prompt rendering shared by data building and training
├── data/                 public corpora and BFCL → episodes; episodes → tokenized per-step SFT examples (build_sft.py)
├── synth/                policy-domain and negotiation simulators, BFCL episode generator, filters, teacher clients
├── train/                train_sft.py (LoRA + trainable token rows, DDP), launch.sh, one script per stage (v2.sh ... v5.sh)
├── eval/                 evaluation wrapper and error analyses
└── report/               collect_results.py (every number above, results.json) and plot_figures.py
```

The scripts assume the project root `~/tool-agent` and the scratch directory `/tmp/tool-agent`. They read the benchmark's
evaluation harness and data from `~/tool-agent/bench/`, which is not redistributed here. The adapter weights (160 MB) are not
included either.

## Reproducing

```bash
bash code/setup_env.sh          # Python 3.11 venv: torch 2.11, transformers 5.13.1, peft 0.19.1, vllm 0.25.1
bash code/get_data.sh           # public corpora, BFCL, Amazon product metadata
```

Then build the episodes:

```bash
python code/data/public_convert.py --src datasets --out data/episodes
python code/data/bfcl_convert.py   --out data/episodes/bfcl_orig.jsonl
bash code/synth/run_claude_stage.sh A 120 20 1500 1000           # policy domains A, new BFCL episodes, first negotiations
python code/synth/sim_negotiation.py --products data/synth/products.jsonl --protocol code/synth/neg_protocol.json --policy \
  --out data/episodes/neg_L1.jsonl --n 3000 --seed 5              # rule-timed negotiations on a local Qwen3-8B teacher
```

Every builder script states its exact command in its docstring.

Finally, train the four stages in order. Each stage continues from the previous one:

```bash
bash code/train/v2.sh <gpu uuids>
bash code/train/v3.sh <gpu uuids>
bash code/train/v4.sh <gpu uuids>
bash code/train/v5.sh <gpu uuids>     # final adapter: runs/v5/ckpt-001324
```

The API teachers read `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` from `.env`. Each client logs its usage and stops at a token or
dollar cap. LLM teachers sample, so regenerated episodes differ in wording. Everything rule-based is seeded and deterministic:
conversion, subsampling, filters, the accept rule, counterfactual pairs and replay.
