"""Recompute every number reported in the paper from the files in results/.

Run from the repository root:

    python verify.py

Uses only the Python standard library. Each check prints PASS/FAIL against the value
printed in the paper. No training data or model weights are needed.
"""
import json
import os
import statistics as st
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")

fails = []


def r1(x):
    """Round half up, matching the paper (Python's round() uses banker's rounding)."""
    return float(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def load(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    po = d["per_order"]
    return [po[str(o)]["accuracy_pct"] for o in range(5)] + [d["overall"]["accuracy_pct"]]


def preds(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return {(p["order"], p["index"]): p["correct"] for p in d["predictions"]}


def check(name, got, want):
    ok = got == want
    if not ok:
        fails.append(name)
    print(("PASS  " if ok else "FAIL  ") + name)
    if not ok:
        print("        got  %s" % got)
        print("        want %s" % want)


def mean_over(files):
    rows = [load(f) for f in files]
    return [r1(st.mean([r[i] for r in rows])) for i in range(6)]


def phase_files(cond):
    """hitom_phase_<cond>_4bit.json plus the two extra seeds."""
    return [os.path.join(RES, "hitom_phase_%s_%s4bit.json" % (cond, s))
            for s in ("", "seed123_", "seed456_")]


def seeded_files(base):
    """<base><seed>_4bit.json for seeds 42, 123, 456."""
    return [os.path.join(RES, "%s%s_4bit.json" % (base, s))
            for s in ("42", "123", "456")]


print("=" * 62)
print("Table 2  HI-TOM, Qwen2.5-7B (mean over 3 seeds)")
print("=" * 62)
TABLE2 = {
    "Perception-only": ([63.6, 56.0, 42.6, 47.4, 47.4, 51.4], phase_files("perception_only")),
    "Perception-only (text)": ([51.7, 50.6, 43.1, 43.1, 48.5, 47.4], seeded_files("hitom_perception_freetext_seed")),
    "No-reasoning": ([69.6, 58.5, 39.2, 41.1, 41.3, 49.9], phase_files("no_reasoning")),
    "Decision-only": ([67.5, 58.5, 40.0, 38.5, 38.9, 48.7], phase_files("decision_only")),
    "Full": ([66.9, 59.0, 38.6, 35.4, 38.3, 47.7], phase_files("full")),
    "Reasoning-only": ([68.2, 59.4, 38.3, 35.6, 39.0, 48.1], phase_files("reasoning_only")),
    "Free-form CoT": ([66.0, 58.9, 39.9, 35.6, 39.0, 47.9], seeded_files("hitom_7b_full_freetext_seed")),
}
for name, (want, files) in TABLE2.items():
    check("Table 2  %-22s" % name, mean_over(files), want)

check("Table 2  %-22s" % "Base",
      [r1(x) for x in load(os.path.join(RES, "hitom_base_4bit.json"))],
      [65.8, 55.4, 45.4, 42.9, 44.6, 50.8])

print()
print("=" * 62)
print("Table 3  OpenToM (seed 42 is stored in opentom_phase_results.json)")
print("=" * 62)
with open(os.path.join(RES, "opentom_phase_results.json"), encoding="utf-8") as f:
    agg = json.load(f)
TABLE3 = {
    "Perception-only": ("phase_perception_only", [88.0, 52.0, 76.0]),
    "Full": ("phase_full", [83.8, 51.8, 73.2]),
    "Reasoning-only": ("phase_reasoning_only", [81.4, 47.6, 70.1]),
}
for name, (key, want) in TABLE3.items():
    s42 = [agg[key][k]["accuracy_pct"] for k in ("first_order", "second_order", "overall")]
    rest = []
    slug = name.lower().replace("-only", "_only").replace("-", "_")
    for s in ("seed123", "seed456"):
        p = os.path.join(RES, "opentom_%s_%s.json" % (slug, s))
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        rest.append([d[k]["accuracy_pct"] for k in ("first_order", "second_order", "overall")])
    rows = [s42] + rest
    got = [r1(st.mean([r[i] for r in rows])) for i in range(3)]
    check("Table 3  %-22s" % name, got, want)

dec = []
for s in ("seed42", "seed123", "seed456"):
    with open(os.path.join(RES, "opentom_decision_only_%s.json" % s), encoding="utf-8") as f:
        d = json.load(f)
    dec.append([d[k]["accuracy_pct"] for k in ("first_order", "second_order", "overall")])
check("Table 3  %-22s" % "Decision-only",
      [r1(st.mean([r[i] for r in dec])) for i in range(3)], [80.4, 35.1, 65.3])

print()
print("=" * 62)
print("Table 4  training recursion depth (mean over 3 seeds)")
print("=" * 62)
for n, want in ((1, [68.1, 59.9, 39.7, 39.4, 38.6, 49.1]),
                (2, [70.6, 59.0, 38.3, 35.6, 38.6, 48.4]),
                (3, [65.7, 61.3, 37.1, 36.3, 38.9, 47.8])):
    files = [os.path.join(RES, "hitom_depth_n%d_seed%s_4bit.json" % (n, s))
             for s in ("42", "123", "456")]
    check("Table 4  N=%d" % n, mean_over(files), want)

print()
print("=" * 62)
print("Table 5  Llama-3.1-8B (mean over 3 seeds)")
print("=" * 62)
LL = os.path.join(RES, "llama")
check("Table 5  %-22s" % "Base",
      [r1(x) for x in load(os.path.join(LL, "hitom_llama_base_4bit.json"))][:5],
      [45.0, 51.7, 38.3, 28.8, 22.9])
for name, want in (("perception_only", [50.7, 49.6, 32.5, 27.9, 26.4]),
                   ("reasoning_only", [50.1, 47.9, 33.5, 27.8, 26.5])):
    files = [os.path.join(LL, "hitom_llama_%s_seed%s_4bit.json" % (name, s))
             for s in ("42", "123", "456")]
    rows = [load(f) for f in files]
    check("Table 5  %-22s" % name,
          [r1(st.mean([r[i] for r in rows])) for i in range(5)], want)

print()
print("=" * 62)
print("Section 4.5  Qwen2.5-14B (seeds 42 and 123)")
print("=" * 62)
R14 = os.path.join(RES, "14b")
for name, want in (("perception_only", [85.0, 58.3, 39.2, 32.9, 33.8]),
                   ("reasoning_only", [80.6, 56.5, 40.0, 34.2, 35.6])):
    files = [os.path.join(R14, "hitom_14b_%s_seed%s_4bit.json" % (name, s)) for s in ("42", "123")]
    rows = [load(f) for f in files]
    check("Section 4.5  %-18s" % name,
          [r1(st.mean([r[i] for r in rows])) for i in range(5)], want)

print()
print("=" * 62)
print("Item-level discordant counts")
print("=" * 62)


def discordant(a_files, b_files, order):
    x = y = 0
    for fa, fb in zip(a_files, b_files):
        A, B = preds(fa), preds(fb)
        x += sum(1 for k in A if k[0] == order and A[k] and not B.get(k, False))
        y += sum(1 for k in A if k[0] == order and B.get(k, False) and not A[k])
    return [x, y]


def item_avg_counts(a_files, b_files, order):
    def avg(files):
        rows = [preds(f) for f in files]
        keys = [k for k in rows[0] if k[0] == order]
        return {k: st.mean([r[k] for r in rows]) for k in keys}
    A, B = avg(a_files), avg(b_files)
    return [sum(1 for k in A if A[k] > B[k]), sum(1 for k in B if B[k] > A[k])]


P = phase_files("perception_only")
R = phase_files("reasoning_only")
T = seeded_files("hitom_perception_freetext_seed")
F = seeded_files("hitom_7b_full_freetext_seed")
BASE = [os.path.join(RES, "hitom_base_4bit.json")]

check("O3  perception vs reasoning (item-averaged)", item_avg_counts(P, R, 3), [66, 16])
check("O4  perception vs reasoning (item-averaged)", item_avg_counts(P, R, 4), [49, 15])
check("O3  perception JSON vs text (pooled)", discordant(P, T, 3), [153, 122])
check("O4  perception JSON vs text (pooled)", discordant(P, T, 4), [129, 137])
check("O3  perception vs free-form (pooled)", discordant(F, P, 3), [34, 119])
check("O3  free-form vs base (pooled)", discordant(BASE * 3, F, 3), [88, 35])
check("O3  reasoning vs base (pooled)", discordant(BASE * 3, R, 3), [75, 22])

print()
print("=" * 62)
print("Section 4.6  answer-probability analysis (probing_results_v3)")
print("=" * 62)
PROBE = os.path.join(ROOT, "probing_results_v3")
with open(os.path.join(PROBE, "logit_analysis_perception_only.json"), encoding="utf-8") as f:
    lp = {(x["order"], x["sample_id"]): x for x in json.load(f)}
with open(os.path.join(PROBE, "logit_analysis_reasoning_only.json"), encoding="utf-8") as f:
    lr = {(x["order"], x["sample_id"]): x for x in json.load(f)}
keys = [k for k in lp if k[0] in (3, 4) and k in lr]
won = sum(1 for k in keys if lp[k]["prob_correct_sequence"] > lr[k]["prob_correct_sequence"])
check("Section 4.6  O3-O4 items with P(correct) higher (%d of %d)" % (won, len(keys)),
      round(r1(100.0 * won / len(keys)), 1), 61.3)

print()
print("=" * 62)
if fails:
    print("FAILED: %d check(s): %s" % (len(fails), ", ".join(fails)))
    raise SystemExit(1)
print("All checks passed.")
