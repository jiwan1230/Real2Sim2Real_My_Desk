"""Run from data/loops/. chain17 (hangR_*.json): hang table per object, paired comparisons, the hook re-measurement's accuracy and the
loop's turn in the hand during the carry."""
import glob, json
import numpy as np
from math import comb
TRAIN = ["key", "key_small_ring", "key_big_ring", "key_oval_ring", "box_heavy", "cylinder", "light_tag"]
HELD = ["key_d_ring", "key_carabiner", "disc", "rigid_loop_cylinder", "flat_loop_box"]
B = "KLORT"
data = {}
for v in TRAIN + HELD:
    try:
        data[v] = [r for r in json.load(open(f"hangR_{v}.json")) if r.get("picked")]
    except FileNotFoundError:
        pass
def sign_p(a, b):
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(0, min(a, b) + 1)) / 2 ** n) if n else 1.0
print("| 물체 | 집음 | K | L | O | R | T | K 계획 없음 |")
for grp, names in (("학습", TRAIN), ("평가만", HELD)):
    tot = np.zeros(7, int)
    for v in names:
        if v not in data: continue
        res = data[v]
        c = [len(res)] + [sum(r[b]["after"] for r in res) for b in B] + [sum("plan_failed" in r["K"] for r in res)]
        tot += c
        print(f"| {v} | " + " | ".join(map(str, c)) + " |")
    print(f"| {grp} 합계 | " + " | ".join(f"{x}" for x in tot) + " |")
allr = [r for v in data for r in data[v]]
for grp, names in (("train", TRAIN), ("held", HELD), ("all", TRAIN + HELD)):
    rs = [r for v in names if v in data for r in data[v]]
    has = [r for r in rs if "plan_failed" not in r["K"]]
    print(grp, "K first plan", len(has), "of", len(rs), "| hung with plan:", {b: sum(r[b]["after"] for r in has) for b in B},
          "| L where K no plan:", sum(r["L"]["after"] for r in rs if r not in has), "/", len(rs) - len(has))
    for a, b in (("R", "K"), ("O", "K"), ("T", "K"), ("L", "K"), ("O", "L")):
        x = sum(r[a]["after"] and not r[b]["after"] for r in rs); y = sum(r[b]["after"] and not r[a]["after"] for r in rs)
        print(f"   {a} only {x} vs {b} only {y} (sign test p = {sign_p(x, y):.2f})")
# measurement at the hook (R's first look)
M = [(r["variant"], r["R"]["measure"][0]) for r in allr if r["R"].get("measure")]
found = [(v, m) for v, m in M if m.get("found")]
print(f"\nmeasured at the hook: {len(M)} carries, SAM3 found {len(found)}, fit used {sum(m['used'] for _, m in found)}")
def stat(xs): return f"median {np.median(xs):5.2f}  mean {np.mean(xs):5.2f}  p90 {np.percentile(xs, 90):5.2f}"
for name, sel in (("prior", lambda m: m["prior"]), ("fit (always)", lambda m: m["fit"]), ("used (3 px gate)", lambda m: m["used_err"])):
    print(f"  {name:18s} curve mm {stat([sel(m)['curve_mm'] for _, m in found])} | normal deg {stat([sel(m)['normal_deg'] for _, m in found])}")
for name, sel in (("prior", lambda m: m["prior"]), ("fit (always)", lambda m: m["fit"])):
    big = [m for _, m in found if m["prior"]["normal_deg"] >= 15]
    print(f"  prior normal >= 15 deg ({len(big)}): {name:12s} normal deg {stat([sel(m)['normal_deg'] for m in big])}")
better = sum(m["fit"]["normal_deg"] < m["prior"]["normal_deg"] - 3 for _, m in found)
worse = sum(m["fit"]["normal_deg"] > m["prior"]["normal_deg"] + 3 for _, m in found)
print(f"  fit normal better by > 3 deg: {better}, worse by > 3 deg: {worse}, of {len(found)}")
ub = sum(m["used"] and m["fit"]["normal_deg"] > m["prior"]["normal_deg"] + 3 for _, m in found)
ug = sum(m["used"] and m["fit"]["normal_deg"] < m["prior"]["normal_deg"] - 3 for _, m in found)
nb = sum((not m["used"]) and m["fit"]["normal_deg"] < m["prior"]["normal_deg"] - 3 for _, m in found)
print(f"  gate: used and better {ug}, used and worse {ub}, not used though better {nb}")
# the loop's turn in the hand during the carry (truth)
print("\nturn during the carry (R, truth, from the lift to the insertion's start):")
for v in data:
    t = [r["R"]["measure"][0]["turned"]["deg"] for r in data[v] if r["R"].get("measure") and "turned" in r["R"]["measure"][0]]
    t += [r["R"]["turned"]["deg"] for r in data[v] if "turned" in r["R"] and not r["R"].get("measure")]
    if t:
        print(f"  {v:20s} n {len(t):2d}  median {np.median(t):5.1f}  >= 5 deg {sum(x >= 5 for x in t):2d}  >= 20 deg {sum(x >= 20 for x in t):2d}  max {max(t):5.1f}")
T = [r["R"]["measure"][0]["turned"] for r in allr if r["R"].get("measure") and r["R"]["measure"][0].get("turned", {}).get("deg", 0) >= 5]
if T:
    print(f"  turns >= 5 deg: {len(T)}; axis nearer the closing axis than the wire: {sum(x['from_closing_deg'] < x['from_wire_deg'] for x in T)}"
          f"; median from closing {np.median([x['from_closing_deg'] for x in T]):.0f} deg, from wire {np.median([x['from_wire_deg'] for x in T]):.0f} deg")
