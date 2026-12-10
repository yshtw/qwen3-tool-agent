"""Per-step SFT examples rendered exactly like the evaluator's prompts.

The prompt of step i is the evaluator's own `eval.format.render_prompt(messages[:i], tools)` (imported from the benchmark harness, so the
string is byte-identical to what the evaluator feeds vLLM). The target is the rest of the chat-template rendering of messages[:i+1]
up to and including <|im_end|>. Prompt and target are tokenized separately, as vLLM tokenizes the prompt alone.
"""
import os
import sys

PACK = os.path.abspath(os.environ.get("BENCH_PACK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench")))
if PACK not in sys.path:
    sys.path.insert(0, PACK)
from eval import format as F  # noqa: E402  (the evaluator's renderer)

IM_END = "<|im_end|>"
IM_END_ID = 151645
ADDED_TOKENS = list(range(151644, 151669))     # the 25 chat/control tokens whose Base rows are untrained


def tokenizer():
    return F.tokenizer()


def render_step(messages, tools, i, tok):
    """messages[i] must be an assistant message. Returns (prompt_text, target_text); target ends with <|im_end|>."""
    if messages[i]["role"] != "assistant":
        raise ValueError(f"message {i} is {messages[i]['role']}, not assistant")
    prompt = F.render_prompt(messages[:i], tools, tok)
    full = tok.apply_chat_template(messages[:i + 1], tools=tools or None, tokenize=False, add_generation_prompt=False,
                                   enable_thinking=False)
    if not full.startswith(prompt):
        raise ValueError("chat template prefix mismatch")
    target = full[len(prompt):]
    if not target.endswith(IM_END + "\n"):
        raise ValueError("target does not end with <|im_end|>")
    return prompt, target[:-1]


def encode_step(prompt, target, tok):
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(target, add_special_tokens=False)["input_ids"]
    if not t or t[-1] != IM_END_ID:
        raise ValueError("target tokens do not end with <|im_end|>")
    return p, t


def assistant_steps(messages):
    """Indices of assistant messages (each is one training step)."""
    return [i for i, m in enumerate(messages) if m["role"] == "assistant"]


def step_kind(messages, i):
    """Mirror of the evaluator's step types: after a user message the first reply is 'after_user', after a tool result 'after_tool';
    the target is 'call' when the assistant message has tool calls."""
    prev = next((m["role"] for m in reversed(messages[:i]) if m["role"] != "system"), "user")
    has_call = bool(messages[i].get("tool_calls"))
    where = "after_tool" if prev == "tool" else "after_user"
    if where == "after_tool" and has_call:
        return "must_call"
    if where == "after_tool":
        return "tool_text"
    return "user_call" if has_call else "user_text"
