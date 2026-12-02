"""Show raw message.content for candidate models on the repo's breakdown prompt.

Prints the raw string so it is obvious whether a model returns its JSONL in
content (usable by the repository) or only in a separate reasoning field.
"""

import sys
import time

from openai import OpenAI

sys.path.insert(0, ".")
from src.helpers.sayless import BREAKDOWN_PROMPT  # noqa: E402

client = OpenAI(base_url="http://172.21.129.16:11434/v1", api_key="ollama", timeout=600)

ANSWER = (
    "To find the vertical asymptotes of y = x/(x^2+1), set the denominator to zero: "
    "x^2 + 1 = 0. This gives x^2 = -1, which has no real solutions. "
    "Therefore the denominator is never zero for real x, so the function has no "
    "vertical asymptotes. Final answer: 0."
)

for model in sys.argv[1:]:
    t0 = time.time()
    try:
        r = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant whose job is to break down your inputs into a set of small claims so that a human can easily check each one. Be concise: in particular, divide the entire output into no more than 12 claims."},
                {"role": "user", "content": BREAKDOWN_PROMPT + ANSWER},
            ],
            max_tokens=1000,
            temperature=0,
        )
        msg = r.choices[0].message
        content = msg.content
        print(f"--- {model}: {time.time()-t0:.1f}s len(content)={len(content or '')}", flush=True)
        print(repr(content)[:700], flush=True)
        extra = getattr(msg, "reasoning", None)
        if extra:
            print(f"    (separate reasoning field, {len(extra)} chars)", flush=True)
    except Exception as e:  # noqa: BLE001 - probe
        print(f"--- {model}: FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)
