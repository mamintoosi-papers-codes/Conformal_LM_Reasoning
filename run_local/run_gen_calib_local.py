"""Run the repository's Stage-1 generation pipeline against a local model.

Calls the repository's own generate_data() with the same breakdown prompt and the
same confidence-method list as src/gen_calib.py. Only these differ from the original
configuration, and all are execution adaptations, not methodological changes:

  original : Together API, meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo, 50 problems
  this run : local OpenAI-compatible endpoint, any local instruct model, N problems

The MATH problems come from data/MATH.json, which is exactly what gen_calib.py writes
(dataset["test"][0:50] of competition_math). The Hugging Face dataset id no longer
resolves, so the repository's own copy is used - identical content and order.

Optional chunking: generate_data() writes its JSON only after the last problem, so a
crash loses all work. --chunk-size runs groups of problems into separate part files
and merges them into the canonical data/<PREFIX>_open_subclaims.json at the end. The
merged file has the same shape as a single run, and finished parts are reused on a
re-run, so a long 50-problem run can be resumed.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())

from run_local.local_client import NEmulatingClient  # noqa: E402
import src.helpers.get_subs_scores as gss  # noqa: E402
from src.helpers.get_subs_scores import generate_data  # noqa: E402
from src.gen_calib import BREAKDOWN_PROMPT, CONFIDENCE_METHODS_RAW  # noqa: E402


def _normalise_subclaim_types():
    """Work around an upstream fragility in the breakdown step.

    BREAKDOWN_PROMPT asks for lines shaped ``{subclaim:[CLAIM], gpt-score:[CONF]}``.
    The paper's Llama-3.1-70B emits bare strings/numbers, but models that follow the
    template literally emit one-element lists, and src/helpers/graphs.py then fails
    with "TypeError: can only concatenate str (not \"list\") to str" while building
    the adjacency-list prompt. Only the representation of the parsed claim is
    normalised; the claim text and confidence value are unchanged, and no repository
    file is modified.
    """
    original = gss.get_subclaims

    def get_subclaims_normalised(client, output, model, *args, **kwargs):
        subclaims = original(client, output, model, *args, **kwargs)
        for s in subclaims or []:
            claim = s.get("subclaim")
            if isinstance(claim, list):
                s["subclaim"] = " ".join(str(c) for c in claim)
            score = s.get("gpt-score")
            if isinstance(score, list):
                s["gpt-score"] = float(score[0]) if score else 0.0
        return subclaims

    gss.get_subclaims = get_subclaims_normalised


def _merge(prefix, num_parts, num_problems):
    merged = []
    for k in range(num_parts):
        part = f"data/{prefix}_part{k}_open_subclaims.json"
        merged.extend(json.load(open(part))["data"])
    out = f"data/{prefix}_open_subclaims.json"
    json.dump({"data": merged[:num_problems]}, open(out, "w"), indent=4)
    return out, merged[:num_problems]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("LOCAL_MODEL", "gemma3:27b"))
    ap.add_argument("--base-url", default=os.environ.get(
        "LOCAL_OPENAI_BASE_URL", "http://127.0.0.1:11434/v1"))
    ap.add_argument("--num-problems", type=int, default=1)
    ap.add_argument("--start", type=int, default=0, help="first problem index")
    ap.add_argument("--prefix", default="MATH_local")
    ap.add_argument("--chunk-size", type=int, default=0,
                    help="problems per resumable part file (0 = single run)")
    ap.add_argument("--methods", default=None,
                    help="comma separated confidence methods; default: repo list")
    args = ap.parse_args()

    methods = args.methods.split(",") if args.methods else CONFIDENCE_METHODS_RAW
    problems = json.load(open("data/MATH.json"))["problem"]
    problems = problems[args.start: args.start + args.num_problems]

    print(f"problems={len(problems)} (from index {args.start}) model={args.model}", flush=True)
    print(f"endpoint={args.base_url} prefix={args.prefix} methods={methods}", flush=True)
    print(f"chunk_size={args.chunk_size or 'off'}", flush=True)

    client = NEmulatingClient(base_url=args.base_url)
    _normalise_subclaim_types()

    t_all = time.time()

    if not args.chunk_size:
        # Single pass: the repository writes data/<prefix>_open_subclaims.json itself.
        t0 = time.time()
        generate_data(
            args.prefix,
            problems,
            client,
            args.model,
            BREAKDOWN_PROMPT,
            methods,
            open_source=True,
            create_graphs=True,
        )
        print(f"generation finished in {time.time()-t0:.1f}s", flush=True)
        out_file = f"data/{args.prefix}_open_subclaims.json"
    else:
        num_parts = 0
        for start in range(0, len(problems), args.chunk_size):
            part_problems = problems[start: start + args.chunk_size]
            part_prefix = f"{args.prefix}_part{num_parts}"
            part_file = f"data/{part_prefix}_open_subclaims.json"
            num_parts += 1
            if os.path.exists(part_file):
                print(f"\npart {num_parts-1}: already complete, reusing {part_file}", flush=True)
                continue
            print(f"\npart {num_parts-1}: problems {start}..{start+len(part_problems)-1}", flush=True)
            t0 = time.time()
            generate_data(
                part_prefix,
                part_problems,
                client,
                args.model,
                BREAKDOWN_PROMPT,
                methods,
                open_source=True,
                create_graphs=True,
            )
            print(f"part {num_parts-1} finished in {time.time()-t0:.1f}s", flush=True)
        out_file, _ = _merge(args.prefix, num_parts, len(problems))
        print(f"\nmerged {num_parts} part(s) -> {out_file}", flush=True)

    dt = time.time() - t_all
    data = json.load(open(out_file))["data"]
    print(f"total {dt:.1f}s ({dt/max(1,len(problems)):.1f}s/problem) -> {out_file}", flush=True)
    for i, q in enumerate(data):
        graph = q.get("dep_graph")
        print(f"  q{i}: claims={len(q['claims'])} dep_graph={len(graph) if graph else graph}",
              flush=True)


if __name__ == "__main__":
    main()
