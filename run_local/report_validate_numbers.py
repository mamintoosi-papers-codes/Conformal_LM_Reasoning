"""Print the numbers behind src/validate.py's two plots.

Uses validate.py's own calibration()/validation() functions with the exact
`methods`, `calib_alphas` and `valid_alphas` configuration from its __main__ block,
so the output is the numeric content of out/calib_plot.png and out/valid_plot.png.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from src.validate import calibration, validation  # noqa: E402

in_path = sys.argv[1] if len(sys.argv) > 1 else "data/MATH_annotations.json"

methods = [
    ["Subgraph Filtering", "blue", "simult", "graph", "manual", 0],
    ["Descendants Weight Boosting", "red", "simult", "graph", "manual", 0.5],
    ["Baseline", "orange", "ind", "ind", "manual", 0],
]
calib_alphas = np.arange(0.25, 0, -0.025)
valid_alphas = np.linspace(0, 0.25, 13)[1:]

summary = {"in_path": in_path, "calib_alphas": calib_alphas.tolist(),
           "valid_alphas": valid_alphas.tolist(), "methods": {}}

for method in methods:
    name = method[0]
    fact_calib, _ = calibration(method, calib_alphas, in_path)
    fact_valid, claims_retained, err = validation(method, valid_alphas, in_path)

    print(f"\n=== {name} (filter={method[2]}, calib_anno={method[3]}, "
          f"valid_anno={method[4]}, beta={method[5]}) ===")
    print("calibration:")
    print(f"{'1-alpha':>8} {'realized':>9}")
    for a, f in zip(calib_alphas, fact_calib):
        print(f"{1-a:8.3f} {f:9.3f}")
    print("validation:")
    print(f"{'alpha':>6} {'realized_fact':>13} {'claims_retained':>15} {'stderr':>7}")
    for a, f, c, e in zip(valid_alphas, fact_valid, claims_retained, err):
        print(f"{a:6.3f} {f:13.3f} {c:15.3f} {e:7.3f}")

    summary["methods"][name] = {
        "calibration": {"target": [1 - a for a in calib_alphas], "realized": fact_calib},
        "validation": {"alpha": valid_alphas.tolist(), "realized": fact_valid,
                       "claims_retained": claims_retained, "stderr": err},
    }

out = "out/validate_numbers.json"
json.dump(summary, open(out, "w"), indent=2)
print(f"\nwrote {out}")
