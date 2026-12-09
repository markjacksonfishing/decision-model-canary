#!/usr/bin/env python3
"""Run the same canary and bag tests against TypeSafe Jev (POST /v1/systemone).

Requests built by canary.py / bags.py in OpenAI Decisions shape are translated to
Jev's shape, and Jev's answers are translated back so the same scoring code runs.
The untranslated Jev response is kept in each log record as raw_response.

  jev.py smoke
  jev.py canary <sweep|depth|repeat|order> [canary.py flags]
  jev.py bags <run|report> [bags.py flags]

Key: TYPESAFE_API_KEY.  JEV_LONG=1 adds TypeSafe-Danger-Zone-Long-Context: true.
JEV_MODEL overrides the model (default jev-1.14.0).
"""
import hashlib, json, os, sys, time, urllib.request, urllib.error
import canary, bags

URL = "https://api.typesafe.ai/v1/systemone"
MODEL = os.environ.get("JEV_MODEL", "jev-1.14.0")
LONG = os.environ.get("JEV_LONG") == "1"
CANARY_LOG = os.path.join(canary.HERE, "jev_responses.jsonl")
BAGS_LOG = os.path.join(canary.HERE, "jev_bags.jsonl")
log_path = CANARY_LOG
KEY_ENV = "TYPESAFE_API_KEY"
EXTRA_HEADERS = {}
UNWRAP = lambda raw: raw  # provider envelope -> body with model/answers/usage


def to_jev(body):
    qs = {}
    for q in body["questions"]:
        if q["type"] == "predicate":
            qs[q["name"]] = {"type": "noul", "instructions": q["instructions"]}
        elif q["type"] == "choice":
            qs[q["name"]] = {"type": "choice", "instructions": q["instructions"],
                             "criteria": {c["value"]: c.get("description") for c in q["choices"]}}
        else:
            raise ValueError(q["type"])
    return {"model": MODEL, "state": body["input"], "questions": qs}


def from_jev(body, raw):
    """Back to the Decisions shape: answers as a list in question order."""
    if not isinstance(raw.get("answers"), dict):
        return raw
    out = []
    for q in body["questions"]:
        a = raw["answers"].get(q["name"])
        if a is None:
            out.append({"type": "missing", "name": q["name"]})
        elif a.get("type") == "noul":
            out.append({"type": "predicate", "name": q["name"], "probability": a.get("noul")})
        elif a.get("type") == "choice":
            p = a.get("probabilities") or {}
            out.append({"type": "choice", "name": q["name"], "choice": a.get("choice"),
                        "confidence": a.get("confidence"),
                        "probabilities": [{"value": c["value"], "probability": p.get(c["value"])}
                                          for c in q["choices"]]})
        else:
            out.append({"type": a.get("type", "unknown"), "name": q["name"], "raw": a})
    u = raw.get("usage", {})
    return {"model": raw.get("model"), "answers": out,
            "usage": {"input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens")}}


def call(body, meta):
    jbody = to_jev(body)
    raw_bytes = json.dumps(jbody).encode()
    headers = {"Content-Type": "application/json", "User-Agent": "decisions-canary/1.0",
               "Authorization": "Bearer " + os.environ[KEY_ENV].strip()}
    headers.update(EXTRA_HEADERS)
    if LONG:
        headers["TypeSafe-Danger-Zone-Long-Context"] = "true"
    status = text = None
    for attempt in range(6):
        req = urllib.request.Request(URL, data=raw_bytes, headers=headers)
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                status, text = resp.status, resp.read().decode()
        except urllib.error.HTTPError as e:
            status, text = e.code, e.read().decode()
            if status in (429, 529, 500, 502, 503):
                time.sleep(float(e.headers.get("retry-after") or 2 ** attempt))
                continue
        break
    try:
        raw = json.loads(text)
    except ValueError:
        raw = {"unparsed": text[:2000]}
    if status == 200:
        raw = UNWRAP(raw)
    parsed = from_jev(body, raw) if status == 200 else raw
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "meta": meta, "status": status,
           "latency_s": round(time.time() - t0, 2), "attempts": attempt + 1,
           "long_context_header": LONG, "requested_model": MODEL,
           "input_chars": len(body["input"]), "body_sha256": hashlib.sha256(raw_bytes).hexdigest(),
           "questions": jbody["questions"], "response": parsed, "raw_response": raw}
    with open(log_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return status, parsed


canary.call = call


def main():
    global log_path
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    which, rest = sys.argv[1], sys.argv[2:]
    needs_key = not (which == "bags" and rest[:1] == ["report"])
    if needs_key and not os.environ.get(KEY_ENV, "").strip():
        sys.exit(KEY_ENV + " not set")
    if which == "smoke":
        body = {"input": "The package arrived with a broken screen.",
                "questions": [{"type": "predicate", "name": "damaged",
                               "instructions": "Does the customer report a damaged item?"},
                              {"type": "choice", "name": "department",
                               "instructions": "Which department should handle this complaint?",
                               "choices": [{"value": "billing"}, {"value": "shipping"}]}]}
        status, parsed = call(body, {"tag": "smoke"})
        print(status, json.dumps(parsed, indent=1))
        print("raw:", open(log_path).readlines()[-1][-900:])
    elif which == "canary":
        sys.argv = ["canary.py"] + rest
        os.environ.setdefault("OPENAI_API_KEY", "unused")  # canary.main only checks presence
        canary.main()
    elif which == "bags":
        log_path = BAGS_LOG
        bags.LOG = BAGS_LOG
        canary.call = call
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd", choices=["run", "report"])
        ap.add_argument("--n", type=int, default=100)
        ap.add_argument("--seed", type=int, default=7)
        a = ap.parse_args(rest)
        bags.run(a.n, a.seed) if a.cmd == "run" else bags.report()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
