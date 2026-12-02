"""Check a candidate local model on the repository's subclaim-breakdown step.

Runs src.helpers.sayless.get_subclaims on a real MATH answer and reports whether
the JSONL parses. Prints the raw model output when parsing fails.
"""

import os
import sys
import time

from openai import OpenAI

sys.path.insert(0, os.getcwd())
from src.helpers.sayless import get_subclaims, query_model  # noqa: E402

BASE_URL = os.environ.get("LOCAL_OPENAI_BASE_URL", "http://172.21.129.16:11434/v1")
PROMPT = (
    "How many vertical asymptotes does the graph of y = x/(x^2 + 1) have?"
)

model = sys.argv[1]

client = OpenAI(base_url=BASE_URL, api_key="ollama", timeout=600)

t0 = time.time()
answer = query_model(client, PROMPT, model, max_tokens=500, temperature=0)
print(f"[{model}] answer in {time.time()-t0:.1f}s")
print(answer)
print("-" * 60)

t0 = time.time()
subclaims = get_subclaims(client, answer, model)
print(f"[{model}] breakdown in {time.time()-t0:.1f}s -> {len(subclaims) if subclaims else None} subclaims")
if subclaims:
    for s in subclaims:
        print("  -", s)
else:
    print("PARSE FAILED")
