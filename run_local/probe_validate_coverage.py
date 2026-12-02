"""Unattended check that src/validate.py's statistics run on the archived annotations.

Mirrors what validate.py does (r_score + highest_risk_graph with manual annotations)
for every question, and reports any subgraph that would trigger the interactive
annotation prompt. Reads stdin from /dev/null, so a prompt surfaces as EOFError.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from src.helpers.non_conformity import r_score, highest_risk_graph  # noqa: E402

PATH = sys.argv[1] if len(sys.argv) > 1 else "data/archive/annotated/MATH_annotations.json"
data = json.load(open(PATH))["data"]
np.random.seed(42)
noise = np.random.normal(0, 1, len(data))

prompts = 0
for i, q in enumerate(data):
    try:
        r = r_score(q, noise[i], "simult", "manual", beta=0, in_path=PATH)
        highest_risk_graph(0.1, noise[i], q, "simult", beta=0)
        r2 = r_score(q, noise[i], "simult", "manual", beta=0.5, in_path=PATH)
        highest_risk_graph(0.1, noise[i], q, "simult", beta=0.5)
        print(f"{i:3d} ok  r(beta=0)={r}  r(beta=0.5)={r2}", flush=True)
    except EOFError:
        prompts += 1
        print(f"{i:3d} PROMPT NEEDED (unannotated subgraph reached)", flush=True)

print(f"\nquestions={len(data)} prompt_required={prompts}")
sys.exit(1 if prompts else 0)
