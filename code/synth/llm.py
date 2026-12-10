"""Async teacher client: local vLLM OpenAI-compatible servers (round-robin, bounded concurrency, retries), or the Claude API
when TEACHER_MODEL names a Claude model (claude_llm.ClaudePool, same interface)."""
import asyncio
import json
import os
import re

from openai import AsyncOpenAI


LEDGER = os.path.expanduser(os.environ.get("API_LEDGER", "~/tool-agent/logs/api_tokens.jsonl"))
DAILY_CAP = int(os.environ.get("API_DAILY_CAP", "2300000"))   # user limit 2.5M/day; keep a safety margin


def api_used_today():
    import datetime
    day = datetime.date.today().isoformat()
    if not os.path.exists(LEDGER):
        return 0
    return sum(json.loads(l)["tokens"] for l in open(LEDGER) if l.startswith('{"day": "' + day))


def api_record(tokens):
    import datetime
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"day": datetime.date.today().isoformat(), "tokens": int(tokens)}) + "\n")


class BudgetExceeded(Exception):
    pass


class VLLMPool:
    def __init__(self, urls=None, model=None, concurrency=64, timeout=1800):
        urls = urls or os.environ.get("TEACHER_URLS", "http://localhost:8000/v1").split(",")
        key = os.environ.get("OPENAI_API_KEY", "local")
        self.remote = any("api.openai.com" in u for u in urls)
        self.clients = [AsyncOpenAI(base_url=u, api_key=key if "api.openai.com" in u else "local", timeout=timeout, max_retries=0)
                        for u in urls]
        self.model = model or os.environ.get("TEACHER_MODEL")
        self.sem = asyncio.Semaphore(concurrency * len(self.clients))
        self.n = 0

    async def chat(self, messages, tools=None, temperature=0.7, top_p=0.8, max_tokens=4096, thinking=False, retries=3, **extra):
        body = {"chat_template_kwargs": {"enable_thinking": thinking}, "top_k": 20}
        body.update(extra.pop("extra_body", {}))
        async with self.sem:
            for attempt in range(retries):
                c = self.clients[self.n % len(self.clients)]
                self.n += 1
                try:
                    if self.remote:   # OpenAI API: no vLLM-only sampling knobs; reasoning models take max_completion_tokens
                        kw = dict(model=self.model, messages=messages, max_completion_tokens=max_tokens, **extra)
                        if thinking is False:
                            kw.setdefault("reasoning_effort", "low")
                    else:
                        kw = dict(model=self.model, messages=messages, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                                  extra_body=body, **extra)
                    if tools:
                        kw["tools"] = tools
                    if self.remote and api_used_today() >= DAILY_CAP:
                        raise BudgetExceeded(f"API tokens used today >= {DAILY_CAP}")
                    r = await c.chat.completions.create(**kw)
                    if self.remote and r.usage:
                        api_record(r.usage.total_tokens)
                    return r.choices[0]
                except BudgetExceeded:
                    raise
                except Exception as e:  # noqa: BLE001
                    if attempt == retries - 1:
                        print("LLM call failed:", repr(e)[:300], flush=True)
                        return None
                    await asyncio.sleep(3 * (attempt + 1))

    async def text(self, messages, **kw):
        ch = await self.chat(messages, **kw)
        return (ch.message.content or "") if ch else None

    async def json(self, messages, retries=3, **kw):
        """Ask for a JSON object; parse the first {...} block of the reply (after any <think>)."""
        for _ in range(retries):
            t = await self.text(messages, **kw)
            if t is None:
                continue
            obj = extract_json(t)
            if obj is not None:
                return obj
        return None


def Pool(urls=None, model=None, concurrency=64, **kw):
    model = model or os.environ.get("TEACHER_MODEL") or ""
    if model.startswith("claude-"):
        from claude_llm import ClaudePool
        return ClaudePool(model=model, concurrency=min(concurrency, 16), **kw)
    return VLLMPool(urls=urls, model=model or None, concurrency=concurrency, **kw)


def extract_json(text):
    text = text.split("</think>")[-1]
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    cand = m.group(1) if m else text
    start = min([i for i in (cand.find("{"), cand.find("[")) if i >= 0], default=-1)
    if start < 0:
        return None
    dec = json.JSONDecoder()
    try:
        obj, _ = dec.raw_decode(cand[start:])
        return obj
    except ValueError:
        return None


def tool_calls_of(choice):
    """OpenAI tool_calls -> [{"name", "arguments"(dict)}]; malformed arguments -> None entry."""
    out = []
    for tc in (choice.message.tool_calls or []) if choice else []:
        try:
            args = json.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else tc.function.arguments
        except ValueError:
            args = None
        out.append({"name": tc.function.name, "arguments": args})
    return out


def run(coro):
    return asyncio.run(coro)
