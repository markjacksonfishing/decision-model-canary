#!/usr/bin/env python3
"""Four-model summary from the logged responses. No network calls.

Bag metrics are computed on the bags that every model answered in full, so the
models are compared on identical items. Writes summary.json and prints tables.
"""
import json, os, statistics
import bags
from bags import COLOURS, TAUS, spearman, boot_ci

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [("gpt-6-luna", "bags.jsonl", "responses.jsonl"),
          ("jev-1.14.0", "jev_bags.jsonl", "jev_responses.jsonl"),
          ("clef", "clef_bags.jsonl", "clef_responses.jsonl"),
          ("clef-flash", "clef-flash_bags.jsonl", "clef-flash_responses.jsonl")]
FORMS = ["predicate", "four_way", "two_way"]


def load_bags(path):
    """bag id -> {form: [(answer, exact) x4], 'top_ok': bool, 'top_p': float, 'pos': [...]}"""
    recs = {}
    for line in open(os.path.join(HERE, path)):
        r = json.loads(line)
        if r["meta"].get("tag") == "bag":
            recs[(r["meta"]["bag"]["id"], r["meta"]["kind"])] = r
    out = {}
    for i in sorted({k[0] for k in recs}):
        a, b = recs.get((i, "A")), recs.get((i, "B"))
        if not a or not b or a["status"] != 200 or b["status"] != 200:
            continue
        bag = a["meta"]["bag"]
        exact = {c: n / bag["total"] for c, n in bag["counts"].items()}
        ans = {x["name"]: x for x in a["response"]["answers"] + b["response"]["answers"]}
        if len(ans) != 9 or any(x["type"] not in ("predicate", "choice") for x in ans.values()):
            continue  # a refusal or missing answer: bag not usable for this model
        four = {p["value"]: p["probability"] for p in ans["four_way"]["probabilities"]}
        two = {c: next(p["probability"] for p in ans[f"two_{c}"]["probabilities"]
                       if p["value"] == f"The drawn token is {c}.") for c in COLOURS}
        pred = {c: ans[f"pred_{c}"]["probability"] for c in COLOURS}
        out[i] = {"predicate": [(pred[c], exact[c]) for c in COLOURS],
                  "four_way": [(four[c], exact[c]) for c in COLOURS],
                  "two_way": [(two[c], exact[c]) for c in COLOURS],
                  "top_ok": exact[ans["four_way"]["choice"]] == max(exact.values()),
                  "top_p": max(four.values()), "top_exact": max(exact.values()),
                  "pos_answer": [four[c] for c in bag["order"]],
                  "pos_exact": [exact[c] for c in bag["order"]]}
    return out


def mae(s):
    return statistics.fmean(abs(a - e) for a, e in s)


def wrong(s):
    w = t = 0
    for a, e in s:
        for tau in TAUS:
            if e == tau:
                continue
            t += 1
            w += (a > tau) != (e > tau)
    return 100 * w / t


def canary_summary(path):
    ok, absent, errors, ends = [], [], [], []
    for line in open(os.path.join(HERE, path)):
        r = json.loads(line)
        m = r["meta"]
        if "size" not in m:
            continue
        if r["status"] != 200:
            errors.append((m["size"], r["status"]))
            continue
        tok = r["response"]["usage"]["input_tokens"]
        p = {a["name"]: a.get("probability") for a in r["response"]["answers"]}
        if m["depth"] is None:
            absent.append(p["canary"])
        else:
            ok.append((tok, m["depth"], p["canary"]))
            if m["depth"] == 1.0:
                ends.append((tok, p["canary"]))
    return {"requests_ok": len(ok) + len(absent), "requests_rejected": len(errors),
            "canary_present_min": min(p for _, _, p in ok), "canary_absent_max": max(absent),
            "largest_input_tokens_read_with_canary_at_end": max(ends)[0],
            "canary_at_end_at_that_size": max(ends)[1],
            "error_statuses": sorted({s for _, s in errors})}


def main():
    data = {name: load_bags(bp) for name, bp, _ in MODELS}
    common = sorted(set.intersection(*(set(d) for d in data.values())))
    summary = {"common_bags": len(common), "bags_answered": {n: len(d) for n, d in data.items()},
               "models": {}, "canary": {}}
    base = {i: [(0.25, e) for _, e in data[MODELS[0][0]][i]["predicate"]] for i in common}
    flat = lambda d: [x for v in d.values() for x in v]
    summary["constant_25pct_guess"] = {"mae": mae(flat(base)), "wrong_pct": wrong(flat(base)),
                                       "wrong_ci": boot_ci(base, wrong)}
    for name, _, cp in MODELS:
        d = {i: data[name][i] for i in common}
        m = {}
        for f in FORMS:
            ev = {i: d[i][f] for i in common}
            fl = flat(ev)
            m[f] = {"mae": mae(fl), "mae_ci": boot_ci(ev, mae), "wrong_pct": wrong(fl),
                    "wrong_ci": boot_ci(ev, wrong),
                    "spearman": spearman([a for a, _ in fl], [e for _, e in fl]),
                    "mean_abs_sum_minus_1": statistics.fmean(abs(sum(a for a, _ in v) - 1) for v in ev.values()),
                    "mean_sum": statistics.fmean(sum(a for a, _ in v) for v in ev.values())}
        m["top_pick_correct"] = sum(d[i]["top_ok"] for i in common)
        m["mean_top_probability"] = statistics.fmean(d[i]["top_p"] for i in common)
        m["mean_exact_top_probability"] = statistics.fmean(d[i]["top_exact"] for i in common)
        m["mean_answer_by_listed_position"] = [statistics.fmean(d[i]["pos_answer"][k] for i in common) for k in range(4)]
        m["mean_exact_by_listed_position"] = [statistics.fmean(d[i]["pos_exact"][k] for i in common) for k in range(4)]
        summary["models"][name] = m
        summary["canary"][name] = canary_summary(cp)
    with open(os.path.join(HERE, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    names = [n for n, _, _ in MODELS]
    print(f"bags answered in full: {summary['bags_answered']}; compared on the {len(common)} common bags\n")
    print(f"{'':<34}" + "".join(f"{n:>22}" for n in names))
    for f in FORMS:
        print(f"{f + ' MAE (wrong decisions %)':<34}" + "".join(
            f"{'%.3f (%.1f%%)' % (summary['models'][n][f]['mae'], summary['models'][n][f]['wrong_pct']):>22}" for n in names))
    for f in FORMS:
        print(f"{f + ' wrong % 95% CI':<34}" + "".join(
            f"{'[%.1f, %.1f]' % tuple(summary['models'][n][f]['wrong_ci']):>22}" for n in names))
    for f in FORMS:
        print(f"{f + ' mean |sum-1|':<34}" + "".join(f"{summary['models'][n][f]['mean_abs_sum_minus_1']:>22.3f}" for n in names))
    print(f"{'four_way spearman':<34}" + "".join(f"{summary['models'][n]['four_way']['spearman']:>22.2f}" for n in names))
    print(f"{'top pick correct':<34}" + "".join(f"{summary['models'][n]['top_pick_correct']:>22}" for n in names))
    print(f"{'mean top probability':<34}" + "".join(f"{summary['models'][n]['mean_top_probability']:>22.2f}" for n in names))
    print(f"{'first-listed option, mean answer':<34}" + "".join(f"{summary['models'][n]['mean_answer_by_listed_position'][0]:>22.2f}" for n in names))
    print(f"{'last-listed option, mean answer':<34}" + "".join(f"{summary['models'][n]['mean_answer_by_listed_position'][3]:>22.2f}" for n in names))
    m0 = summary["models"][names[0]]
    print(f"exact: top {m0['mean_exact_top_probability']:.2f}, first-listed {m0['mean_exact_by_listed_position'][0]:.2f}, last-listed {m0['mean_exact_by_listed_position'][3]:.2f}")
    g = summary["constant_25pct_guess"]
    print(f"constant 25% guess: MAE {g['mae']:.3f}, wrong {g['wrong_pct']:.1f}% [{g['wrong_ci'][0]:.1f}, {g['wrong_ci'][1]:.1f}]\n")
    for n in names:
        print(n, json.dumps(summary["canary"][n]))


if __name__ == "__main__":
    main()
