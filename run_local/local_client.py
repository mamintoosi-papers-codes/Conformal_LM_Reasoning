"""OpenAI-compatible client shim for local endpoints that ignore the `n` parameter.

Two adaptations are needed for a local Ollama endpoint, neither of which touches the
repository:

1. `n` emulation. The repository requests several completions per call in
   src/helpers/sayless.py:get_frequency_scores(n_samples=5). Ollama's
   OpenAI-compatible layer accepts `n` but always returns one choice, which would
   silently degrade the frequency-confidence method. This shim re-issues the request
   once per requested sample so the caller receives as many choices as it asked for,
   preserving the repository's semantics (n independent temperature-1 samples).

2. Per-call timing. Setting LOCAL_LOG_TIMING=1 appends one line per request with
   latency and completion-token count, which is how the throughput numbers in the
   report were measured.
"""

import os
import time

from openai import OpenAI

_TIMING = os.environ.get("LOCAL_LOG_TIMING", "0") not in ("0", "", "false")


def _log_timing(model, n, dt, response):
    try:
        usage = getattr(response, "usage", None)
        out_tok = getattr(usage, "completion_tokens", None)
    except Exception:  # noqa: BLE001 - timing is best effort
        out_tok = None
    rate = f"{out_tok/dt:.1f} tok/s" if out_tok and dt > 0 else "n/a"
    print(f"[timing] model={model} n={n} {dt:.1f}s out_tokens={out_tok} {rate}", flush=True)


class _NEmulatingCompletions:
    def __init__(self, inner):
        self._inner = inner

    def create(self, *args, **kwargs):
        n = int(kwargs.get("n", 1) or 1)
        model = kwargs.get("model")
        t0 = time.time()
        if n <= 1:
            response = self._inner.create(*args, **kwargs)
            if _TIMING:
                _log_timing(model, 1, time.time() - t0, response)
            return response

        kwargs = dict(kwargs)
        kwargs["n"] = 1
        responses = []
        for _ in range(n):
            responses.append(self._inner.create(*args, **kwargs))
        merged = responses[0]
        for r in responses[1:]:
            merged.choices.extend(r.choices)
        if _TIMING:
            _log_timing(model, n, time.time() - t0, merged)
        return merged


class _ChatProxy:
    def __init__(self, inner_chat):
        self.completions = _NEmulatingCompletions(inner_chat.completions)


class NEmulatingClient:
    """Drop-in replacement for openai.OpenAI whose `n` is honoured by repetition."""

    def __init__(self, base_url, api_key="ollama", timeout=1800):
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.chat = _ChatProxy(self._client.chat)

    def __getattr__(self, item):
        return getattr(self._client, item)
