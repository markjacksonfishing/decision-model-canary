#!/usr/bin/env python3
"""Run the same canary and bag tests against Cloudflare Clef on Workers AI.

Clef's request shape (state + questions map of noul/choice with criteria) matches
Jev's, so this reuses jev.py's translation and only changes endpoint, model and logs.

  clef.py smoke | canary <...> | bags <run|report>     (same arguments as jev.py)

Env: CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID, CLEF_MODEL=clef|clef-flash (default clef)
"""
import os, sys
import canary, jev

model = os.environ.get("CLEF_MODEL", "clef")
acct = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
jev.MODEL = model
jev.URL = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/@cf/cloudflare/{model}"
jev.KEY_ENV = "CLOUDFLARE_API_TOKEN"
jev.LONG = False
# Workers AI REST normally wraps the model output in {"result": ..., "success": ...}
jev.UNWRAP = lambda raw: raw["result"] if isinstance(raw.get("result"), dict) and "answers" in raw["result"] else raw
jev.CANARY_LOG = jev.log_path = os.path.join(canary.HERE, f"{model}_responses.jsonl")
jev.BAGS_LOG = os.path.join(canary.HERE, f"{model}_bags.jsonl")

if __name__ == "__main__":
    needs_net = not (sys.argv[1:3] == ["bags", "report"])
    if needs_net and not acct:
        sys.exit("CLOUDFLARE_ACCOUNT_ID not set")
    jev.main()
