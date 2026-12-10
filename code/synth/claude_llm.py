"""Claude API teacher (default claude-haiku-5-5) behind the same interface as llm.Pool: chat() returns an OpenAI-style choice
(.message.content / .message.tool_calls / .finish_reason), so the synthesis scripts run unchanged.

- Messages and tools in OpenAI format are converted to the Messages API (system -> top-level system, tool_calls -> tool_use
  blocks, role "tool" -> tool_result blocks, consecutive same-role turns merged).
- No sampling parameters (Claude Haiku 5.5 rejects temperature / top_p / top_k).
- Thinking: adaptive (effort medium) only for single-shot requests that ask for it; requests with tools or tool history run
  with thinking off, so no thinking block ever has to be replayed with a tool result.
- Top-level cache_control caches each conversation's growing prefix (the simulators resend the whole history every turn);
  single-shot calls are not cached (a write costs 1.25x input and would never be read).
- Spend is priced per response and appended to a dollar ledger shared by all processes; calls stop at CLAUDE_BUDGET_USD.
- Rate limits: a 429/529 pauses every worker of the pool (honouring retry-after), and such calls retry up to 10 times, so a
  burst of limits slows the run down instead of dropping conversations that were already partly paid for.

  TEACHER_MODEL=claude-haiku-5-5 ANTHROPIC_API_KEY=... python code/synth/domains.py ...
"""
import asyncio
import json
import os
import time
import types

import anthropic

LEDGER = os.path.expanduser(os.environ.get("CLAUDE_LEDGER", "~/tool-agent/logs/claude_cost.jsonl"))
BUDGET = float(os.environ.get("CLAUDE_BUDGET_USD", "28.0"))     # user cap $20 + $10 (2026-11-03), with margin
# $/MTok for prompts <= 100K tokens: input, output; cache write 1.25x input, cache read 0.1x input. Longer prompts: 5x.
PRICE = {"claude-haiku-5-5": (0.10, 0.50)}


class BudgetExceeded(Exception):
    pass


def spent_total():
    if not os.path.exists(LEDGER):
        return 0.0
    return sum(json.loads(l)["usd"] for l in open(LEDGER) if l.strip())


def cost_of(model, u):
    pin, pout = PRICE.get(model, (0.10, 0.50))
    prompt = u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
    if prompt > 100_000:
        pin, pout = pin * 5, pout * 5
    return (u.input_tokens * pin + (u.cache_creation_input_tokens or 0) * pin * 1.25 + (u.cache_read_input_tokens or 0) * pin * 0.1
            + u.output_tokens * pout) / 1e6


def to_claude(messages):
    """OpenAI chat messages -> (system text, Messages API turns)."""
    system, turns, last_ids = [], [], []
    for m in messages:
        role, content = m["role"], m.get("content") or ""
        if role == "system" and not turns:
            system.append(content)
            continue
        if role == "system":                      # later system notes become user text
            role, content = "user", content
        if role == "assistant":
            blocks = [{"type": "text", "text": content}] if content.strip() else []
            last_ids = []
            for k, tc in enumerate(m.get("tool_calls") or []):
                f = tc["function"]
                args = json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"]
                tid = tc.get("id") or f"toolu_{len(turns)}_{k}"
                last_ids.append(tid)
                blocks.append({"type": "tool_use", "id": tid, "name": f["name"], "input": args or {}})
            blocks = blocks or [{"type": "text", "text": "(no reply)"}]
        elif role == "tool":
            tid = m.get("tool_call_id") or (last_ids.pop(0) if last_ids else "toolu_missing")
            role, blocks = "user", [{"type": "tool_result", "tool_use_id": tid, "content": content or "(empty)"}]
        else:
            blocks = [{"type": "text", "text": content if content.strip() else "(empty)"}]
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += blocks
        else:
            turns.append({"role": role, "content": blocks})
    if not turns or turns[0]["role"] != "user":
        turns.insert(0, {"role": "user", "content": [{"type": "text", "text": "(start)"}]})
    if turns[-1]["role"] != "user":                # no prefill on this model: the request must end with a user turn
        turns.append({"role": "user", "content": [{"type": "text", "text": "(continue)"}]})
    for t in turns:                               # tool results must come first in a user turn
        if t["role"] == "user":
            t["content"].sort(key=lambda b: b["type"] != "tool_result")
    return "\n\n".join(system), turns


def tools_to_claude(tools):
    out = []
    for t in tools or []:
        f = t["function"]
        sch = f.get("parameters") or {"type": "object", "properties": {}}
        if sch.get("type") != "object":
            sch = dict(sch, type="object")
        out.append({"name": f["name"], "description": f.get("description") or "", "input_schema": sch})
    return out


def as_choice(resp):
    text = "".join(b.text for b in resp.content if b.type == "text")
    calls = [types.SimpleNamespace(id=b.id, type="function", function=types.SimpleNamespace(name=b.name, arguments=json.dumps(b.input)))
             for b in resp.content if b.type == "tool_use"]
    finish = {"end_turn": "stop", "max_tokens": "length", "tool_use": "tool_calls", "stop_sequence": "stop"}.get(resp.stop_reason,
                                                                                                                 resp.stop_reason)
    return types.SimpleNamespace(message=types.SimpleNamespace(content=text, tool_calls=calls or None), finish_reason=finish)


class ClaudePool:
    def __init__(self, urls=None, model=None, concurrency=16, timeout=600):
        self.model = model or os.environ.get("TEACHER_MODEL", "claude-haiku-5-5")
        self.client = anthropic.AsyncAnthropic(timeout=timeout, max_retries=0)
        self.sem = asyncio.Semaphore(int(os.environ.get("CLAUDE_CONCURRENCY", concurrency)))
        self.spent = spent_total()
        self.session = 0.0
        self.n = 0
        self.pause_until = 0.0     # shared by all workers: set by a rate-limit response
        self.n_limited = 0
        os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
        print(f"claude teacher {self.model}: ${self.spent:.3f} spent so far, budget ${BUDGET:.2f}", flush=True)

    def _record(self, usd, u):
        self.spent += usd
        self.session += usd
        self.n += 1
        with open(LEDGER, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 1), "tag": os.environ.get("CLAUDE_TAG", ""), "usd": round(usd, 7), "in": u.input_tokens, "out": u.output_tokens,
                                "cw": u.cache_creation_input_tokens or 0, "cr": u.cache_read_input_tokens or 0}) + "\n")
        if self.n % 200 == 0:
            self.spent = spent_total()      # other processes share the ledger
            print(f"claude spend: ${self.spent:.3f} total (this process ${self.session:.3f}, {self.n} calls)", flush=True)

    async def chat(self, messages, tools=None, temperature=None, top_p=None, max_tokens=4096, thinking=False, retries=4, **extra):
        extra.pop("extra_body", None)
        want_json = (extra.pop("response_format", None) or {}).get("type") == "json_object"
        system, turns = to_claude(messages)
        if want_json:
            system = (system + "\n\n" if system else "") + "Reply with one JSON object only."
        has_tools = bool(tools) or any(b["type"] in ("tool_use", "tool_result") for t in turns for b in t["content"])
        kw = dict(model=self.model, max_tokens=max_tokens, messages=turns)
        if has_tools or len(turns) > 1:      # multi-turn conversations reuse their prefix; a one-off call would only pay the write
            kw["cache_control"] = {"type": "ephemeral"}
        if system:
            kw["system"] = system
        if tools:
            kw["tools"] = tools_to_claude(tools)
        if thinking and not has_tools:
            kw["thinking"] = {"type": "adaptive"}
            kw["output_config"] = {"effort": "medium"}
            kw["max_tokens"] = max(max_tokens, 16000)
        else:
            kw["thinking"] = {"type": "disabled"}
            kw["output_config"] = {"effort": "low"}
        async with self.sem:
            attempt, limited = 0, 0
            while attempt < retries:
                if (wait := self.pause_until - time.time()) > 0:
                    await asyncio.sleep(wait)
                if self.spent >= BUDGET:
                    raise BudgetExceeded(f"Claude spend ${self.spent:.2f} >= budget ${BUDGET:.2f}")
                try:
                    if kw["max_tokens"] > 16000:
                        async with self.client.messages.stream(**kw) as s:
                            resp = await s.get_final_message()
                    else:
                        resp = await self.client.messages.create(**kw)
                    self._record(cost_of(self.model, resp.usage), resp.usage)
                    if resp.stop_reason == "refusal":
                        return None
                    return as_choice(resp)
                except anthropic.BadRequestError as e:
                    print("claude 400:", str(e)[:300], flush=True)
                    return None
                except anthropic.APIStatusError as e:
                    if e.status_code in (429, 529):
                        limited += 1
                        self._limited(e, limited)
                        if limited >= 10:
                            print("claude call failed after rate limits:", repr(e)[:300], flush=True)
                            return None
                        continue
                    print("claude error:", e.status_code, str(e)[:300], flush=True)
                    if e.status_code < 500:
                        return None
                    attempt += 1
                    await asyncio.sleep(min(60, 4 * 2 ** attempt))
                except anthropic.APIConnectionError as e:
                    attempt += 1
                    await asyncio.sleep(min(60, 4 * 2 ** attempt))
                    if attempt == retries:
                        print("claude call failed:", repr(e)[:300], flush=True)
        return None

    def _limited(self, e, k):
        try:
            after = float(e.response.headers.get("retry-after") or 0)
        except (AttributeError, TypeError, ValueError):
            after = 0.0
        wait = max(after, min(60.0, 5.0 * 2 ** (k - 1)))
        self.pause_until = max(self.pause_until, time.time() + wait)
        self.n_limited += 1
        if self.n_limited % 20 == 1:
            print(f"claude rate limited ({self.n_limited} so far): pausing all workers {wait:.0f}s", flush=True)

    async def text(self, messages, **kw):
        ch = await self.chat(messages, **kw)
        return (ch.message.content or "") if ch else None

    async def json(self, messages, retries=3, **kw):
        from llm import extract_json
        for _ in range(retries):
            t = await self.text(messages, **kw)
            if t is None:
                continue
            obj = extract_json(t)
            if obj is not None:
                return obj
        return None
