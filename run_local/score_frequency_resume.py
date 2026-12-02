"""Resume-friendly frequency scoring: scores only entries missing frequency-score."""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
from run_local.local_client import NEmulatingClient
from src.helpers.get_subs_scores import get_confidence, dump_claims

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/MATH_local_open_subclaims.json")
    ap.add_argument("--model", default=os.environ.get("LOCAL_MODEL", "gemma3:27b"))
    ap.add_argument("--base-url", default=os.environ.get("LOCAL_OPENAI_BASE_URL", "http://127.0.0.1:11434/v1"))
    args = ap.parse_args()

    client = NEmulatingClient(base_url=args.base_url)
    data = json.load(open(args.file))["data"] if False else None
    raw = json.load(open(args.file))
    data = raw["data"]

    # ensure noise
    if "noise" not in data[0]["claims"][0]:
        import numpy as np
        for entry in data:
            for c in entry["claims"]:
                c["noise"] = float(np.random.normal(0, 0.001))
        raw["data"] = data
        dump_claims(data, args.file)

    todo = [i for i, e in enumerate(data) if "frequency-score" not in e["claims"][0]]
    print(f"entries needing frequency: {len(todo)} / {len(data)}", flush=True)

    t0 = time.time()
    for idx in todo:
        entry = data[idx]
        print(f"[{idx}] scoring...", flush=True)
        try:
            scores = get_confidence(entry, "frequency", client, args.model)
            for i, c in enumerate(entry["claims"]):
                c["frequency-score"] = scores[i]
            raw["data"] = data
            dump_claims(data, args.file)
            print(f"[{idx}] done ({time.time()-t0:.0f}s elapsed)", flush=True)
        except Exception as e:
            print(f"[{idx}] ERROR: {e}", flush=True)
            raw["data"] = data
            dump_claims(data, args.file)
            raise

    # frequency+gpt arithmetic
    for entry in data:
        for c in entry["claims"]:
            if "frequency+gpt-score" not in c:
                c["frequency+gpt-score"] = c.get("gpt-score", 0) + c.get("frequency-score", 0)
    raw["data"] = data
    dump_claims(data, args.file)
    print("frequency+gpt scores written", flush=True)

if __name__ == "__main__":
    main()
