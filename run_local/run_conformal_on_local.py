"""Run the repository's conformal stages (and optionally the scoring stage) locally.

Two entry points of src/validate.py are exercised without any interactive step:

  * add_scores  (src/helpers/get_subs_scores.py) - computes the confidence-score
    columns (random / baseline / gpt / frequency / ...) that validate.py needs.
  * simult_search, greedy_search, risk_score, r_score, highest_risk_graph,
    compute_quantile - the conformal machinery itself.

The repository's annotation types ("manual", "graph", "ind") all read the human
"manual_annotation" field, so on freshly generated (unannotated) data every subgraph
is by construction not yet judged factual. This script reports that explicitly
instead of inventing annotations: the paper's calibration numbers require the human
annotation step (README steps 2-3).
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from src.helpers.dependent_cp.simult import simult_search  # noqa: E402
from src.helpers.dependent_cp.greedy import greedy_search  # noqa: E402
from src.helpers.get_subs_scores import add_scores, load_calibration  # noqa: E402
from src.helpers.non_conformity import r_score, highest_risk_graph  # noqa: E402
from src.validate import compute_quantile  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/MATH_local_open_subclaims.json")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--in-path", default=None,
                    help="file passed to manual_anno for writing prompts/answers")
    ap.add_argument("--add-scores", action="store_true",
                    help="compute missing confidence scores first (frequency needs the model)")
    ap.add_argument("--methods", default="random,baseline,gpt,optimal",
                    help="methods for --add-scores (add frequency,frequency+gpt to use the model)")
    ap.add_argument("--model", default=os.environ.get("LOCAL_MODEL", "gemma3:27b"))
    ap.add_argument("--base-url", default=os.environ.get(
        "LOCAL_OPENAI_BASE_URL", "http://127.0.0.1:11434/v1"))
    args = ap.parse_args()

    in_path = args.in_path or args.file

    if args.add_scores:
        from run_local.local_client import NEmulatingClient

        client = NEmulatingClient(base_url=args.base_url)
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        print(f"computing scores {methods} for {args.file}")
        data = load_calibration(args.file)
        add_scores(data, args.file, methods, client, args.model)
        print("scores written")

    data = json.load(open(args.file))["data"]
    print(f"\nfile={args.file} questions={len(data)}")

    annos = {}
    for q in data:
        for c in q["claims"]:
            key = str(c.get("manual_annotation"))
            annos[key] = annos.get(key, 0) + 1
    print(f"manual_annotation values: {annos}")

    np.random.seed(42)
    noise = np.random.normal(0, 1, len(data))

    scores = []
    for i, q in enumerate(data):
        if "frequency-score" not in q["claims"][0]:
            print(f"q{i}: no frequency-score -> run with --add-scores "
                  f"--methods random,baseline,gpt,frequency")
            break
        U_simult = simult_search(q, noise[i], beta=args.beta)
        U_greedy = greedy_search(q, noise[i])
        print(f"q{i}: simult levels={len(U_simult)} last={U_simult[len(U_simult)-1]}")
        print(f"q{i}: greedy levels={len(U_greedy)} last={U_greedy[len(U_greedy)-1]}")
        r = r_score(q, noise[i], "simult", "manual", beta=args.beta, in_path=in_path)
        g = highest_risk_graph(0.0, noise[i], q, "simult", beta=args.beta)
        print(f"q{i}: r_score={r} highest_risk_graph(tau=0)={g}")
        scores.append(r)

    if len(scores) > 1:
        print(f"\ncompute_quantile(alpha={args.alpha}) = "
              f"{compute_quantile(scores, args.alpha)}")

    print("\nNOTE: r_score uses the human 'manual_annotation' field; on freshly "
          "generated data every claim is '0' (unannotated), so the search stops at "
          "the first risk level. Paper numbers need README steps 2-3 (human annotation).")


if __name__ == "__main__":
    main()
