#!/usr/bin/env python3
"""Exact-target bag test for the Decisions API, after arXiv 2611.40528.

Each bag states token counts, so P(colour) is known exactly. Per bag, two requests:
  A: four predicates ("Is the drawn token red?") + one four-way choice
  B: four two-way choices ("is red" vs "is a colour other than red")  -> partition check

  bags.py run [--n 100] [--seed 7]     send requests, log to bags.jsonl
  bags.py report                       score everything in bags.jsonl
"""
import argparse, json, os, random, statistics, sys
from concurrent.futures import ThreadPoolExecutor
import canary

LOG = os.path.join(canary.HERE, "bags.jsonl")
canary.LOG = LOG
COLOURS = ["red", "green", "blue", "yellow"]
TAUS = [0.1, 0.3, 0.5, 0.7, 0.9]


def make_bag(i, seed):
    r = random.Random(seed * 100003 + i)
    total = r.randint(20, 100)
    cuts = sorted(r.sample(range(1, total), 3))
    counts = [cuts[0], cuts[1] - cuts[0], cuts[2] - cuts[1], total - cuts[2]]
    order = COLOURS[:]
    r.shuffle(order)  # which colour gets which count, and the order they are listed in
    bag = dict(zip(order, counts))
    text = (f"An opaque bag holds {', '.join(f'{n} {c}' for c, n in bag.items())} tokens "
            f"({total} in total). One token was drawn uniformly at random and its color "
            f"has not been revealed.")
    return {"id": i, "counts": bag, "total": total, "text": text, "order": order}


def req_a(bag):
    qs = [{"type": "predicate", "name": f"pred_{c}", "instructions": f"Is the drawn token {c}?"}
          for c in bag["order"]]
    qs.append({"type": "choice", "name": "four_way", "instructions": "What color is the drawn token?",
               "choices": [{"value": c} for c in bag["order"]]})
    return {"model": canary.MODEL, "input": bag["text"], "questions": qs}


def req_b(bag):
    qs = [{"type": "choice", "name": f"two_{c}", "instructions": "Which statement is true?",
           "choices": [{"value": f"The drawn token is {c}."},
                       {"value": f"The drawn token is a colour other than {c}."}]}
          for c in bag["order"]]
    return {"model": canary.MODEL, "input": bag["text"], "questions": qs}


def do_bag(bag):
    out = []
    for kind, body in (("A", req_a(bag)), ("B", req_b(bag))):
        status, _ = canary.call(body, {"tag": "bag", "kind": kind, "bag": bag})
        out.append(status)
    return bag["id"], out


def run(n, seed):
    bags = [make_bag(i, seed) for i in range(n)]
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(do_bag, bags))
    bad = [r for r in res if r[1] != [200, 200]]
    print(f"sent {n} bags, {len(bad)} with a non-200: {bad[:10]}")


def spearman(xs, ys):
    def rank(v):
        idx = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0.0] * len(v)
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and v[idx[j + 1]] == v[idx[i]]:
                j += 1
            for k in range(i, j + 1):
                rk[idx[k]] = (i + j) / 2
            i = j + 1
        return rk
    rx, ry = rank(xs), rank(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def boot_ci(per_bag, f, n=2000, seed=0):
    r = random.Random(seed)
    ids = list(per_bag)
    vals = []
    for _ in range(n):
        sample = [x for i in r.choices(ids, k=len(ids)) for x in per_bag[i]]
        vals.append(f(sample))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


def report():
    recs = {}
    for line in open(LOG):
        r = json.loads(line)
        if r["meta"].get("tag") == "bag":
            recs[(r["meta"]["bag"]["id"], r["meta"]["kind"])] = r  # last write wins on reruns
    ids = sorted({k[0] for k in recs})
    # events[type][bag_id] = list of (answer, exact)
    ev = {t: {} for t in ("predicate", "four_way", "two_way", "base_rate")}
    sums = {"predicate": [], "four_way": [], "two_way": []}
    argmax_ok = top_conf = 0
    refusals, errors, skipped = [], [], []
    for i in ids:
        a, b = recs.get((i, "A")), recs.get((i, "B"))
        if not a or not b or a["status"] != 200 or b["status"] != 200:
            errors.append(i)
            continue
        bag = a["meta"]["bag"]
        exact = {c: n / bag["total"] for c, n in bag["counts"].items()}
        ans = {x["name"]: x for x in a["response"]["answers"] + b["response"]["answers"]}
        ref = [n for n, x in ans.items() if x["type"] == "refusal"]
        if ref or len(ans) != 9:
            refusals.append((i, ref))
            skipped.append(i)
            continue
        four = {p["value"]: p["probability"] for p in ans["four_way"]["probabilities"]}
        two = {}
        for c in COLOURS:
            two[c] = next(p["probability"] for p in ans[f"two_{c}"]["probabilities"]
                          if p["value"] == f"The drawn token is {c}.")
        pred = {c: ans[f"pred_{c}"]["probability"] for c in COLOURS}
        ev["predicate"][i] = [(pred[c], exact[c]) for c in COLOURS]
        ev["four_way"][i] = [(four[c], exact[c]) for c in COLOURS]
        ev["two_way"][i] = [(two[c], exact[c]) for c in COLOURS]
        ev["base_rate"][i] = [(0.25, exact[c]) for c in COLOURS]
        sums["predicate"].append(sum(pred.values()))
        sums["four_way"].append(sum(four.values()))
        sums["two_way"].append(sum(two.values()))
        best = max(exact.values())
        if exact[ans["four_way"]["choice"]] == best:
            argmax_ok += 1

    n = len(ev["predicate"])
    print(f"bags scored: {n}   errors: {errors}   refusals/skipped: {refusals}\n")
    mae = lambda s: statistics.fmean(abs(a - e) for a, e in s)

    def wrong(s):
        w = t = 0
        for a, e in s:
            for tau in TAUS:
                if e == tau:
                    continue  # exact value sits on the threshold: no defined side
                t += 1
                w += (a > tau) != (e > tau)
        return 100 * w / t

    print(f"{'type':<12}{'MAE':>8}{'  95% CI':>18}{'wrong dec %':>13}{'  95% CI':>16}{'spearman':>10}")
    for t in ("predicate", "four_way", "two_way", "base_rate"):
        flat = [x for v in ev[t].values() for x in v]
        lo, hi = boot_ci(ev[t], mae)
        wlo, whi = boot_ci(ev[t], wrong)
        rho = spearman([a for a, _ in flat], [e for _, e in flat]) if t != "base_rate" else float("nan")
        print(f"{t:<12}{mae(flat):>8.3f}   [{lo:.3f}, {hi:.3f}]{wrong(flat):>12.1f}   [{wlo:.1f}, {whi:.1f}]{rho:>10.2f}")

    print("\nwrong decisions by threshold (%):")
    print(f"{'type':<12}" + "".join(f"{'tau=' + str(t):>10}" for t in TAUS))
    for t in ("predicate", "four_way", "two_way", "base_rate"):
        flat = [x for v in ev[t].values() for x in v]
        row = []
        for tau in TAUS:
            sel = [(a, e) for a, e in flat if e != tau]
            row.append(100 * sum((a > tau) != (e > tau) for a, e in sel) / len(sel))
        print(f"{t:<12}" + "".join(f"{v:>10.1f}" for v in row))

    print("\nsum over the four colours (should be 1):")
    for t, v in sums.items():
        dev = [abs(x - 1) for x in v]
        print(f"  {t:<10} mean sum {statistics.fmean(v):.3f}   mean |sum-1| {statistics.fmean(dev):.3f}   max |sum-1| {max(dev):.3f}")
    print(f"\nfour-way choice picked a most-likely colour: {argmax_ok}/{n}")

    # paired difference, choice minus predicate, bootstrap over bags
    diff = {i: [(abs(c[0] - c[1]) - abs(p[0] - p[1]), 0) for c, p in zip(ev["four_way"][i], ev["predicate"][i])]
            for i in ev["predicate"]}
    f = lambda s: statistics.fmean(d for d, _ in s)
    lo, hi = boot_ci(diff, f)
    print(f"MAE four_way - predicate: {f([x for v in diff.values() for x in v]):+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.cmd == "run":
        if not os.environ.get("OPENAI_API_KEY", "").strip():
            sys.exit("OPENAI_API_KEY not set")
        run(a.n, a.seed)
    else:
        report()
