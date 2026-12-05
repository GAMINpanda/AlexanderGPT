import json
import os
import re
from dataclasses import dataclass, field
from time import monotonic


def integer(name, default, minimum, maximum):
    value = int(os.environ.get("LOCAL_AI_" + name, default))
    if not minimum <= value <= maximum:
        raise ValueError(f"LOCAL_AI_{name} must be between {minimum} and {maximum}.")
    return value


CONTEXT = integer("CONTEXT", 8192 if os.name == "nt" else 4096, 1024, 40960)
REPLY = integer("REPLY_TOKENS", 512, 64, 4096)
REVIEW_WINDOW = integer("REVIEW_CONTEXT", 3072, 512, 40960)
REVIEW_TOKENS = integer("REVIEW_TOKENS", 320, 64, 2048)
THINK = integer("THINK_TOKENS", 640, 32, 4096)
SUMMARY = integer("SUMMARY_TOKENS", 192, 64, 512)
PRESSURE = integer("COMPACT_PERCENT", 80, 50, 100) / 100
CALLS = integer("MAX_CALLS", 16, 2, 100)
GENERATED = integer("MAX_GENERATED", 4096, 256, 32768)
EXTRA = integer("MAX_ESCALATIONS", 1, 0, 4)
RETRIEVE = integer("RETRIEVE", 1, 0, 1)
ADAPTIVE = integer("ADAPTIVE", 1, 0, 1)
TASK_STATE = integer("TASK_STATE", 1, 0, 1)
LOG = integer("DIAGNOSTICS", 0, 0, 1)
CACHE = integer("PROMPT_CACHE", 1, 0, 1)
CACHE_RAM = integer("CACHE_RAM_MIB", 256, 0, 8192)


class BudgetError(ValueError):
    pass


@dataclass
class Diagnostics:
    started: float = field(default_factory=monotonic)
    call_limit: int | None = None
    generated_limit: int | None = None
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    events: dict = field(default_factory=dict)
    token_counts: dict = field(default_factory=dict)
    reservations: int = 0
    prompt_eval_ms: float = 0
    prompt_eval_tokens: int = 0
    generated_eval_ms: float = 0
    generated_eval_tokens: int = 0
    cached_input_tokens: int = 0
    measured_cache_input_tokens: int = 0
    generated_samples: int = 0
    observed_generated_tokens: int = 0

    def event(self, key, amount=1):
        self.events[key] = self.events.get(key, 0) + amount

    def start(self, limit, reserve=0, reserve_calls=0):
        call_limit = CALLS if self.call_limit is None else self.call_limit
        generated_limit = GENERATED if self.generated_limit is None else self.generated_limit
        if self.calls + reserve_calls >= call_limit:
            raise BudgetError("Inference call budget exhausted.")
        if self.reservations + limit + reserve > generated_limit:
            raise BudgetError("Generation budget exhausted.")
        self.calls += 1
        self.reservations += limit

    def finish(self, limit, prompt, generated, timings=None):
        self.input_tokens += prompt
        self.output_tokens += generated if generated is not None else limit
        if generated is not None:
            self.reservations += generated - limit
            self.generated_samples += 1
            self.observed_generated_tokens += generated
        timings = timings or {}
        prompt_ms = timings.get("prompt_ms")
        generated_ms = timings.get("predicted_ms")
        cache_n = timings.get("cache_n")
        if isinstance(cache_n, (int, float)) and cache_n >= 0:
            self.cached_input_tokens += int(cache_n)
            self.measured_cache_input_tokens += prompt
        if isinstance(prompt_ms, (int, float)) and prompt_ms > 0:
            prompt_n = timings.get("prompt_n")
            self.prompt_eval_tokens += (int(prompt_n) if isinstance(prompt_n, (int, float))
                                        else max(0, prompt - int(cache_n or 0)))
            self.prompt_eval_ms += float(prompt_ms)
        if isinstance(generated_ms, (int, float)) and generated_ms > 0:
            predicted_n = timings.get("predicted_n")
            self.generated_eval_tokens += (int(predicted_n) if isinstance(predicted_n, (int, float))
                                           else int(generated or 0))
            self.generated_eval_ms += float(generated_ms)

    def report(self, operation):
        prompt_rate = (round(self.prompt_eval_tokens * 1000 / self.prompt_eval_ms, 1)
                       if self.prompt_eval_ms else None)
        generation_rate = (round(self.generated_eval_tokens * 1000 / self.generated_eval_ms, 1)
                           if self.generated_eval_ms else None)
        result = {
            "inference_calls": self.calls, "total_input_tokens": self.input_tokens,
            "total_generated_tokens": self.output_tokens,
            "latency_ms": round((monotonic() - self.started) * 1000),
            "prompt_eval_ms": round(self.prompt_eval_ms, 1),
            "prompt_eval_tokens_per_second": prompt_rate,
            "generation_eval_ms": round(self.generated_eval_ms, 1),
            "generation_tokens_per_second": generation_rate,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_reuse_percent": (round(100 * self.cached_input_tokens / self.measured_cache_input_tokens, 1)
                                    if self.measured_cache_input_tokens else None),
            "mean_generated_tokens_per_call": (round(self.observed_generated_tokens / self.generated_samples, 1)
                                                if self.generated_samples else None),
            **self.events,
        }
        if LOG:
            print(json.dumps({"operation": operation, **result}), flush=True)
        return result


def build_context(count, system, prompt, sections, thinking, reserve, window=None, *, current_labels=()):
    """Greedily admit independent items by priority using the real rendered prompt."""
    ceiling = min(CONTEXT, window if window is not None else CONTEXT) - reserve - 32
    threshold = int(ceiling * PRESSURE)

    def messages(parts):
        history = [{"role": "system", "content": system}]
        background = [f"{label}:\n{body}" for label, body in parts if label not in current_labels]
        current = [f"{label}:\n{body}" for label, body in parts if label in current_labels]
        if background:
            history += [
                {"role": "user", "content": "Background data for the next request:\n\n" + "\n\n".join(background)},
                {"role": "assistant", "content": "I will use it as background evidence."},
            ]
        latest = (
            "File excerpts attached to this request:\n\n" + "\n\n".join(current) + "\n\nUser request:\n" + prompt
            if current else prompt
        )
        return history + [{"role": "user", "content": latest}]

    options = {"enable_thinking": thinking}
    admitted = []
    size = count(messages(admitted), options)
    if size > ceiling:
        raise BudgetError(f"Current request uses {size} input tokens, above the {ceiling}-token input budget.")
    dropped = 0
    seen = set()
    for label, body, important in sections:
        body = body.strip()
        fingerprint = " ".join(body.casefold().split())
        if not body or fingerprint in seen:
            continue
        seen.add(fingerprint)
        trial = admitted + [(label, body)]
        candidate = count(messages(trial), options)
        if candidate <= (ceiling if important else threshold):
            admitted, size = trial, candidate
        else:
            dropped += 1
    return messages(admitted), size, dropped, admitted


def route(prompt, mode):
    if mode in ("think", "quick"):
        return mode == "think", False
    if not ADAPTIVE:
        return False, False
    if re.search(
        r"\b(?:prove|derive|debug|race condition|refactor|architecture|multi.step|trade.off|"
        r"reason step|show (?:your|the) (?:work|calculation))\b", prompt, re.I,
    ):
        return True, False
    if len(prompt) < 160 and not re.search(r"\b(?:why|design|explain|analyse|analyze|compare)\b", prompt, re.I):
        return False, False
    return False, True
