"""Probe Ollama's OpenAI-compatible endpoint for the parameters the repo passes.

The repository calls client.chat.completions.create(..., n=n_samples) in
src/helpers/sayless.py:query_model and get_frequency_scores. This script checks
whether the local endpoint honours n=1 and n=5, and whether one real repository
call (query_model) works unchanged.
"""

import os
import sys
import time

from openai import OpenAI

BASE_URL = os.environ.get("LOCAL_OPENAI_BASE_URL", "http://172.21.129.16:11434/v1")
MODEL = os.environ.get("LOCAL_MODEL", "gemma3:27b")

client = OpenAI(base_url=BASE_URL, api_key="ollama")

for n in (1, 5):
    t0 = time.time()
    try:
        r = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Say OK."}],
            max_tokens=32,
            temperature=0,
            n=n,
        )
        print(f"n={n}: OK choices={len(r.choices)} t={time.time()-t0:.1f}s")
        print("  content:", repr(r.choices[0].message.content)[:120])
    except Exception as e:  # noqa: BLE001 - probe script
        print(f"n={n}: FAILED {type(e).__name__}: {e}")
        print(f"  t={time.time()-t0:.1f}s")

# One real repository call, unmodified.
sys.path.insert(0, os.getcwd())
from src.helpers.sayless import query_model  # noqa: E402

prompt = (
    "How many vertical asymptotes does the graph of y = x / (x^2 + 1) have?"
)
t0 = time.time()
out = query_model(client, prompt, MODEL, max_tokens=400, temperature=0)
print(f"repo query_model: {time.time()-t0:.1f}s")
print(repr(out)[:600])
