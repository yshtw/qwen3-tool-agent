"""SFT of Qwen3-0.6B-Base with LoRA + trainable rows for the 25 chat/control tokens, on per-step examples (build_sft.py output).

Loss: per example, the mean token cross-entropy over the target (the assistant message and its <|im_end|>), plus an optional
bonus on the first target token (the call-or-reply decision); examples are combined by their weights. Logits are computed only
at target positions. Batches are token-budget groups of similar-length examples, right-padded with no attention mask (causal
attention never looks at the padding), sharded over DDP ranks.

  torchrun --nproc_per_node N code/train/train_sft.py --data data/sft/v0 --out runs/v0 [--r 64 --alpha 128 --lr 2e-4 --epochs 2]
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as Fn
import torch.utils.checkpoint
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-0.6B-Base"
TOKENIZER = "Qwen/Qwen3-0.6B"
ADDED = list(range(151644, 151669))
EOT = 151643
TOOL_CALL = 151657
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(*a):
    if int(os.environ.get("RANK", 0)) == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def init_added_rows(model, tok, seed=1234):
    """Distinct, meaningful starting rows for the untrained added tokens: the mean embedding of the token's name as words
    (e.g. '<tool_call>' -> ' tool call'), <|im_end|> blended with <|endoftext|>, plus small noise. Becomes the trainable-token init."""
    emb = model.get_input_embeddings().weight
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        trained = emb[:EOT].float()
        std = trained.std().item()
        for tid in ADDED:
            name = tok.convert_ids_to_tokens(tid).strip("<>|/").replace("_", " ")
            pieces = [p for p in tok(" " + name, add_special_tokens=False)["input_ids"] if p < EOT]
            v = trained[pieces].mean(0) if pieces else trained.mean(0)
            if tid == 151645:
                v = 0.5 * v + 0.5 * emb[EOT].float()
            emb[tid] = (v + torch.randn(v.shape, generator=g) * std * 0.1).to(emb.dtype)


class LossModule(nn.Module):
    CHUNK = 1024   # target positions per lm_head chunk (logits are recomputed in backward, never all stored)

    def __init__(self, peft_model):
        super().__init__()
        self.m = peft_model

    def _ce(self, h, tgt):
        return Fn.cross_entropy(self.m.base_model.model.lm_head(h).float(), tgt, reduction="none")

    def forward(self, input_ids, pos, tgt, tok_w, first_idx):
        inner = self.m.base_model.model                     # Qwen3ForCausalLM with LoRA / trainable tokens injected
        h = inner.model(input_ids=input_ids, use_cache=False).last_hidden_state
        h = h.reshape(-1, h.shape[-1])[pos]
        ce = torch.cat([torch.utils.checkpoint.checkpoint(self._ce, h[i:i + self.CHUNK], tgt[i:i + self.CHUNK], use_reentrant=False)
                        for i in range(0, len(tgt), self.CHUNK)])
        with torch.no_grad():
            hit = (inner.lm_head(h[first_idx]).argmax(-1) == tgt[first_idx]).float()
        return (ce * tok_w).sum(), ce.detach(), hit


def make_batches(idx, budget, seed, epoch, max_rows):
    """Token-budget batches of similar length (sorted within shuffled buckets)."""
    rng = random.Random(seed * 1000 + epoch)
    order = list(range(len(idx)))
    rng.shuffle(order)
    lens = (idx["n_prompt"] + idx["n_target"]).astype(np.int64)
    batches, bucket = [], 4096
    for s in range(0, len(order), bucket):
        chunk = sorted(order[s:s + bucket], key=lambda i: lens[i])
        cur, cur_max = [], 0
        for i in chunk:
            L = int(lens[i])
            if cur and (max(cur_max, L) * (len(cur) + 1) > budget or len(cur) >= max_rows):
                batches.append(cur)
                cur, cur_max = [], 0
            cur.append(i)
            cur_max = max(cur_max, L)
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


def collate(batch, toks, idx, first_bonus, device):
    rows = [idx[i] for i in batch]
    T = max(int(r["n_prompt"] + r["n_target"]) for r in rows)
    ids = torch.full((len(rows), T), EOT, dtype=torch.long)
    pos, tgt, w, first = [], [], [], []
    wsum = float(sum(float(r["weight"]) for r in rows))
    for b, r in enumerate(rows):
        P, L, off = int(r["n_prompt"]), int(r["n_target"]), int(r["offset"])
        seq = torch.from_numpy(toks[off:off + P + L].astype(np.int64))
        ids[b, :P + L] = seq
        first.append(len(tgt))
        pos.extend(range(b * T + P - 1, b * T + P + L - 1))
        tgt.extend(seq[P:P + L].tolist())
        ew = float(r["weight"]) / wsum
        w.extend([ew / L * (1.0 + (first_bonus * L if j == 0 else 0.0)) for j in range(L)])
    t = lambda x, dt: torch.tensor(x, dtype=dt, device=device)
    return ids.to(device), t(pos, torch.long), t(tgt, torch.long), t(w, torch.float32), t(first, torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-adapter")
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=128)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--rslora", action="store_true")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--token-lr-mult", type=float, default=3.0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--budget", type=int, default=32768, help="padded tokens per micro-batch per GPU")
    ap.add_argument("--max-rows", type=int, default=64)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--first-bonus", type=float, default=0.0)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--n-saves", type=int, default=8, help="if --save-every is 0: this many evenly spaced checkpoints")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--lora-bf16", action="store_true", help="keep LoRA weights in bf16 (faster; default fp32)")
    ap.add_argument("--no-gc", action="store_true", help="disable gradient checkpointing")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (speed tests)")
    a = ap.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    log(f"world {world}; device {torch.cuda.get_device_name(dev)} uuid-visible {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    torch.manual_seed(a.seed)

    toks_l, idx_l = [], []
    for d in a.data:
        toks_l.append(np.load(os.path.join(d, "tokens.npy"), mmap_mode="r"))
        idx_l.append(np.load(os.path.join(d, "index.npy")))
    if len(a.data) > 1:   # concatenate shards (offsets shifted)
        shift, parts = 0, []
        for t, ix in zip(toks_l, idx_l):
            ix = ix.copy(); ix["offset"] += shift; parts.append(ix); shift += len(t)
        toks = np.concatenate([np.asarray(t) for t in toks_l]); idx = np.concatenate(parts)
    else:
        toks, idx = toks_l[0], idx_l[0]
    log(f"examples {len(idx)} tokens {int((idx['n_prompt'] + idx['n_target']).sum())}")

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        init_added_rows(model, tok)
        cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=TARGETS, use_rslora=a.rslora,
                         trainable_token_indices=ADDED, task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg, autocast_adapter_dtype=not a.lora_bf16)
    if not a.no_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(dev)
    model.train()
    torch.backends.cuda.matmul.allow_tf32 = True
    if rank == 0:
        model.print_trainable_parameters()
    tok_params = [p for n, p in model.named_parameters() if p.requires_grad and "trainable_tokens" in n]
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "trainable_tokens" not in n]
    log(f"trainable tensors: lora {len(lora_params)}, token rows {len(tok_params)}")
    lm = LossModule(model).to(dev)
    net = nn.parallel.DistributedDataParallel(lm, device_ids=[local]) if ddp else lm
    opt = torch.optim.AdamW([{"params": lora_params, "lr": a.lr, "weight_decay": 0.0},
                             {"params": tok_params, "lr": a.lr * a.token_lr_mult, "weight_decay": 0.0}], betas=(0.9, 0.999), fused=True)
    base_lrs = [g["lr"] for g in opt.param_groups]

    n_epochs = math.ceil(a.epochs)
    plan = []
    for ep in range(n_epochs):
        bs = make_batches(idx, a.budget, a.seed, ep, a.max_rows)
        if ep == n_epochs - 1 and a.epochs < n_epochs:
            bs = bs[:int(len(bs) * (a.epochs - ep))]
        bs = bs[:len(bs) // (world * a.accum) * world * a.accum]
        plan += bs
    steps = len(plan) // (world * a.accum)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    warm = max(1, int(steps * a.warmup))
    saves = set()
    if a.save_every:
        saves = set(range(a.save_every, steps + 1, a.save_every))
    elif a.n_saves:
        saves = {max(1, round(steps * (k + 1) / a.n_saves)) for k in range(a.n_saves)}
    saves.add(steps)
    log(f"optimizer steps {steps} (micro-batches {len(plan)}, accum {a.accum}); warmup {warm}; saves at {sorted(saves)}")
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        json.dump(vars(a) | {"steps": steps}, open(os.path.join(a.out, "train_args.json"), "w"), indent=1)

    kinds = json.load(open(os.path.join(a.data[0], "meta.json")))["kinds"]
    t0, tok_count = time.time(), 0
    run_loss, run_n, hits = 0.0, 0, {}
    for step in range(1, steps + 1):
        lr_scale = step / warm if step <= warm else a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (
            1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * lr_scale
        for micro in range(a.accum):
            batch = plan[((step - 1) * a.accum + micro) * world + rank]
            ids, pos, tgt, w, first = collate(batch, toks, idx, a.first_bonus, dev)
            sync = micro == a.accum - 1
            ctx = net.no_sync() if (ddp and not sync) else torch.enable_grad()
            with ctx:
                loss, ce, hit = net(ids, pos, tgt, w, first)
                (loss / a.accum).backward()
            run_loss += loss.item(); run_n += 1; tok_count += int(ids.numel())
            for j, i in enumerate(batch):
                k = kinds[int(idx[i]["kind"])]
                hs = hits.setdefault(k, [0, 0]); hs[0] += float(hit[j]); hs[1] += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % a.log_every == 0 or step == steps:
            el = time.time() - t0
            fh = " ".join(f"{k}:{h[0] / max(1, h[1]):.3f}" for k, h in sorted(hits.items()))
            log(f"step {step}/{steps} loss {run_loss / max(1, run_n):.4f} lr {opt.param_groups[0]['lr']:.2e} "
                f"tok/s/gpu {tok_count / el:.0f} first-token-acc[{fh}]")
            run_loss, run_n, hits = 0.0, 0, {}
        if step in saves and rank == 0:
            d = os.path.join(a.out, f"ckpt-{step:06d}")
            model.save_pretrained(d)
            json.dump({"step": step, "steps": steps}, open(os.path.join(d, "trainer_state.json"), "w"))
            log(f"saved {d}")
        if step in saves and ddp:
            dist.barrier()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
