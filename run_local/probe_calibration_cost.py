"""Timing probe for the model-free part of the pipeline (conformal calibration).

Measures one r_score call and one simult_search call on the authors' archived
MATH annotations, so the cost of src/validate.py can be estimated before running it.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())

from src.helpers.non_conformity import r_score, highest_risk_graph  # noqa: E402
from src.helpers.dependent_cp.simult import simult_search  # noqa: E402
import numpy as np  # noqa: E402

PATH = "data/archive/annotated/MATH_annotations.json"
data = json.load(open(PATH))["data"]
n = len(data)
print(f"questions={n}")

np.random.seed(42)
noise = np.random.normal(0, 1, n)

# One simult_search
t0 = time.time()
U = simult_search(data[0], noise[0], beta=0)
print(f"simult_search: {time.time()-t0:.4f}s, levels={len(U)}")

# One full r_score with manual annotations (may prompt if a subgraph is unannotated)
t0 = time.time()
s = r_score(data[0], noise[0], "simult", "manual", beta=0, in_path=PATH)
print(f"r_score(manual): {time.time()-t0:.4f}s -> {s}")

t0 = time.time()
s2 = r_score(data[0], noise[0], "simult", "graph", beta=0, in_path=PATH)
print(f"r_score(graph): {time.time()-t0:.4f}s -> {s2}")

# Estimate the full calibration() cost: 10 alphas x 100 reps x 25 calib r_scores
t0 = time.time()
for q, nz in list(zip(data, noise))[:25]:
    r_score(q, nz, "simult", "graph", beta=0, in_path=PATH)
per_25 = time.time() - t0
print(f"25 r_score(graph) calls: {per_25:.2f}s")
print(f"estimated calibration() total (10 alphas x 100 reps x 25): {per_25*10*100/60:.1f} min")

t0 = time.time()
for q, nz in list(zip(data, noise))[:25]:
    highest_risk_graph(0.1, nz, q, "simult", beta=0)
print(f"25 highest_risk_graph calls: {time.time()-t0:.2f}s")
