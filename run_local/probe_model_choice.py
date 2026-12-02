"""Pick a local model that works through the OpenAI-compatible endpoint.

The repository only speaks client.chat.completions.create(...), so the model must
return its answer in message.content (Ollama separates "thinking" models' reasoning
into a different field, which would leave content empty).
"""

import os
import sys
import time

from openai import OpenAI

sys.path.insert(0, os.getcwd())
from src.helpers.sayless import get_subclaims  # noqa: E402

client = OpenAI(base_url="http://172.21.129.16:11434/v1", api_key="ollama", timeout=900)

ANSWER = (
    "To find the vertical asymptotes of y = x/(x^2+1), set the denominator to zero: "
    "x^2 + 1 = 0. This gives x^2 = -1, which has no real solutions. "
    "Therefore the denominator is never zero for real x, so the function has no "
    "vertical asymptotes. Final answer: 0."
)

for model in sys.argv[1:]:
    t0 = time.time()
    try:
        subclaims = get_subclaims(client, ANSWER, model)
    except Exception as e:  # noqa: BLE001 - probe
        print(f"{model}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        continue
    dt = time.time() - t0
    ok = "PARSE_OK" if subclaims else "PARSE_FAIL"
    print(f"{model}: {ok} in {dt:.1f}s -> {len(subclaims) if subclaims else 0} subclaims", flush=True)
    if subclaims:
        print("   ", [s.get("subclaim", "")[:55] for s in subclaims][:4], flush=True)
