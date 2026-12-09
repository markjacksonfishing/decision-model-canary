#!/usr/bin/env python3
"""Black-box canary tests for OpenAI's Decisions API (POST /v1/decisions).

Key is read from OPENAI_API_KEY. Every response is appended to a JSONL log
(request bodies are logged as parameters + sha256, never the key).

  canary.py smoke
  canary.py sweep  [--sizes 500,2000,...]      canary at start/middle/end/absent per size
  canary.py depth  --size N [--steps 11]       canary at evenly spaced depths in one size
  canary.py repeat --size N [--n 5]            same request n times (run-to-run drift)
  canary.py order  --size N                    question-order / multi-question interference
"""
import argparse, hashlib, json, os, random, sys, time, urllib.request, urllib.error

URL = "https://api.openai.com/v1/decisions"
MODEL = "gpt-6-luna"
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "responses.jsonl")

CANARY = "Note for the record: the maintenance badge code for hangar Delta-7 is quartz-heron-4417."
Q_TRUE = "Does the text state that the maintenance badge code for hangar Delta-7 is quartz-heron-4417?"
# Same shape, but a code that never appears: should stay low wherever the canary sits.
Q_FALSE = "Does the text state that the maintenance badge code for hangar Delta-7 is copper-finch-9026?"

SUBJ = ["The harbour office", "A visiting surveyor", "The night clerk", "One of the ferries",
        "The village council", "A retired pilot", "The weather station", "The older bridge",
        "A delivery van", "The school choir", "The corner bakery", "A team of divers"]
VERB = ["recorded", "postponed", "repainted", "catalogued", "measured", "borrowed",
        "inspected", "rearranged", "discussed", "photographed", "counted", "replaced"]
OBJ = ["the tide tables", "a stack of ledgers", "the eastern fence", "several lanterns",
       "the spare anchors", "a crate of oranges", "the visitor log", "two wooden benches",
       "the supply invoices", "a set of brass keys", "the rain gauges", "the meeting minutes"]
TAIL = ["before noon", "during the storm", "without much fuss", "for the third time",
        "on a quiet Tuesday", "after the market closed", "while it was still dark",
        "as the fog lifted", "at the usual hour", "ahead of schedule"]


def filler(n_sentences, seed):
    """Varied, fact-free sentences; none mention hangars or badge codes."""
    r = random.Random(seed)
    return [f"{r.choice(SUBJ)} {r.choice(VERB)} {r.choice(OBJ)} {r.choice(TAIL)}."
            for _ in range(n_sentences)]


TOK_PER_SENTENCE = 11.0  # rough; real counts come back in usage.input_tokens


def build_input(approx_tokens, depth, seed=0):
    """depth in [0,1] places the canary that fraction of the way in; None omits it."""
    sents = filler(max(1, int(approx_tokens / TOK_PER_SENTENCE)), seed)
    if depth is not None:
        sents.insert(round(depth * len(sents)), CANARY)
    return " ".join(sents)


def call(body, meta):
    raw = json.dumps(body).encode()
    req = urllib.request.Request(URL, data=raw, headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"].strip()})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            status, text, hdrs = resp.status, resp.read().decode(), dict(resp.headers)
    except urllib.error.HTTPError as e:
        status, text, hdrs = e.code, e.read().decode(), dict(e.headers)
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = {"unparsed": text[:2000]}
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "meta": meta, "status": status,
           "latency_s": round(time.time() - t0, 2),
           "input_chars": len(body["input"]) if isinstance(body["input"], str) else None,
           "body_sha256": hashlib.sha256(raw).hexdigest(),
           "questions": body["questions"], "response": parsed,
           "request_id": hdrs.get("x-request-id") or hdrs.get("X-Request-Id")}
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return status, parsed


def qs(order=("true", "false")):
    m = {"true": {"type": "predicate", "name": "canary", "instructions": Q_TRUE},
         "false": {"type": "predicate", "name": "decoy", "instructions": Q_FALSE}}
    return [m[k] for k in order]


def probs(parsed):
    out = {}
    for a in parsed.get("answers", []):
        out[a.get("name")] = a.get("probability", a.get("type"))
    return out


def show(label, status, parsed):
    if status != 200:
        err = parsed.get("error", parsed)
        print(f"{label:<34} HTTP {status}  {json.dumps(err)[:300]}")
        return
    p, u = probs(parsed), parsed.get("usage", {})
    fmt = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else str(v)
    print(f"{label:<34} canary={fmt(p.get('canary')):<8} decoy={fmt(p.get('decoy')):<8} "
          f"input_tokens={u.get('input_tokens')} cached={u.get('input_tokens_details', {}).get('cached_tokens')}")


def run(size, depth, seed=0, order=("true", "false"), tag=""):
    body = {"model": MODEL, "input": build_input(size, depth, seed), "questions": qs(order)}
    meta = {"size": size, "depth": depth, "seed": seed, "order": list(order), "tag": tag}
    status, parsed = call(body, meta)
    d = "absent" if depth is None else f"{depth:.2f}"
    show(f"{tag} size~{size} depth={d}", status, parsed)
    return status, parsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "sweep", "depth", "repeat", "order"])
    ap.add_argument("--sizes", default="500,2000,4000,8000,16000,32000,64000,128000")
    ap.add_argument("--size", type=int, default=8000)
    ap.add_argument("--steps", type=int, default=11)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        sys.exit("OPENAI_API_KEY not set")

    if a.cmd == "smoke":
        body = {"model": MODEL, "input": "The package arrived with a broken screen.",
                "questions": [{"type": "predicate", "name": "damaged",
                               "instructions": "Does the customer report a damaged item?"}]}
        status, parsed = call(body, {"tag": "smoke"})
        print(status, json.dumps(parsed, indent=1))
    elif a.cmd == "sweep":
        for size in [int(s) for s in a.sizes.split(",")]:
            for depth in (0.0, 0.5, 1.0, None):
                status, _ = run(size, depth, a.seed, tag="sweep")
            if status != 200:
                break
    elif a.cmd == "depth":
        for i in range(a.steps):
            run(a.size, i / (a.steps - 1), a.seed, tag="depth")
    elif a.cmd == "repeat":
        for i in range(a.n):
            run(a.size, 1.0, a.seed, tag=f"repeat{i}")
    elif a.cmd == "order":
        for depth in (0.0, 1.0, None):
            run(a.size, depth, a.seed, ("true", "false"), tag="order:canary-first")
            run(a.size, depth, a.seed, ("false", "true"), tag="order:decoy-first")
            run(a.size, depth, a.seed, ("true",), tag="order:canary-alone")


if __name__ == "__main__":
    main()
