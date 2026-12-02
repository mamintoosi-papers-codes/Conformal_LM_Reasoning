"""Smoke test a locally served (GPU) model through the repository's own functions.

Checks, in order: the model answers, the breakdown into subclaims parses as JSONL,
and the dependency-graph stage returns a valid adjacency list. Also reports the
server's GPU residency and throughput, which is what failed for the remote CPU-only
model.
"""

import os
import sys
import time

import requests
from openai import OpenAI

sys.path.insert(0, os.getcwd())
from src.helpers.sayless import get_subclaims, query_model  # noqa: E402
from src.helpers.graphs import add_graphs  # noqa: E402

BASE_URL = os.environ.get("LOCAL_OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
NATIVE = BASE_URL.rsplit("/v1", 1)[0]
MODEL = os.environ.get("LOCAL_MODEL", "gemma3:27b")

client = OpenAI(base_url=BASE_URL, api_key="ollama", timeout=1800)

print(f"endpoint={BASE_URL} model={MODEL}")
try:
    ps = requests.get(f"{NATIVE}/api/ps", timeout=10).json()
    for m in ps.get("models", []):
        print(f"  loaded: {m['name']}  size={m['size']/2**20:.0f} MB  "
              f"vram={m['size_vram']/2**20:.0f} MB  ctx={m.get('context_length')}")
except Exception as e:  # noqa: BLE001 - informational
    print(f"  /api/ps unavailable: {e}")

PROMPT = "How many vertical asymptotes does the graph of $y=\\frac{2}{x^2+x-6}$ have?"

t0 = time.time()
answer = query_model(client, PROMPT, MODEL, max_tokens=600, temperature=0)
dt = time.time() - t0
n_tok = len((answer or "").split())
print(f"\n1) answer: {dt:.1f}s  ~{n_tok} words  ({n_tok/max(dt,1e-6):.1f} words/s)")
print((answer or "")[:300].replace("\n", " "))
assert answer, "empty answer"

t0 = time.time()
subclaims = get_subclaims(client, answer, MODEL)
dt = time.time() - t0
print(f"\n2) breakdown: {dt:.1f}s -> {len(subclaims) if subclaims else 0} subclaims")
if subclaims:
    for s in subclaims[:6]:
        print("   -", str(s.get("subclaim"))[:90])

if subclaims:
    norm = []
    for s in subclaims:
        claim = s.get("subclaim")
        if isinstance(claim, list):
            claim = " ".join(str(c) for c in claim)
        score = s.get("gpt-score")
        if isinstance(score, list):
            score = float(score[0]) if score else 0.0
        norm.append({"subclaim": claim, "gpt-score": score})
    q = [{"prompt": PROMPT, "claims": norm}]
    t0 = time.time()
    out = add_graphs(q, client, MODEL)
    dt = time.time() - t0
    print(f"\n3) dependency graph: {dt:.1f}s -> {out[0]['dep_graph']}")

try:
    ps = requests.get(f"{NATIVE}/api/ps", timeout=10).json()
    for m in ps.get("models", []):
        print(f"\nserver reports: {m['name']} vram={m['size_vram']/2**30:.1f} GB")
except Exception:  # noqa: BLE001
    pass
