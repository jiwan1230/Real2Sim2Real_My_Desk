"""Grasp scorer: P(success | candidate), trained on grasp_data.py's runs. Inputs (key_pick_eval.score_input): the
candidate's features from perception and how crowded its arm path is in the depth map; label (--label): "clean"
(default) = held with nothing but the key and desk touched, "held", or "held_top" (the old top-wire rule).
Reports, with whole scenes held out (5-fold by seed), how often the first pick would succeed: the fixed order's
first uncrowded candidate (the rule without a scorer), the scorer's top candidate (key_pick_eval.choose), a random
one, and the oracle (any candidate). Then fits on everything and saves the model.

    python grasp_score.py data/key_kp_drop/grasp_data_a.json [more.json] --out data/key_kp_drop/grasp_scorer.pkl

Loop objects (grasp_data.py --loop, one file per object): the loop features join the inputs, scenes are grouped by
object and seed, the tally is also per object, and --by-object holds out whole objects instead (leave one object
out): how the scorer does on an object it never saw.

    python grasp_score.py data/loops/grasp_*.json --by-object --out data/loops/grasp_scorer_loop.pkl
"""
import argparse
import json
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from key_pick_eval import FEATURES, LOOP_FEATURES, score_input

FEATURES = FEATURES + ("crowded",)
LABELS = {"clean": lambda c: c["held"] and not set(c["robot_hit"]) - {"desk_top"},
          "held": lambda c: c["held"], "held_top": lambda c: c["held_top"]}


def model():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=0)


def first_uncrowded(order, cands):
    """pe.pick's choice: the first candidate in `order` with nothing near its path, else the least crowded."""
    return min(order, key=lambda i: (cands[i]["near"] > 0, cands[i]["near"], list(order).index(i)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default="clean", choices=list(LABELS))
    ap.add_argument("--by-object", action="store_true", help="hold out whole objects (leave one object out)")
    ap.add_argument("--compare", default=None, help="an earlier scorer's pickle, also tallied (e.g. the key-only v2)")
    args = ap.parse_args()
    scenes = [s for f in args.data for s in json.load(open(f)) if s.get("cands")]
    lab = LABELS[args.label]
    X = np.array([score_input(c) for s in scenes for c in s["cands"]])
    y = np.array([lab(c) for s in scenes for c in s["cands"]], int)
    names = FEATURES + (LOOP_FEATURES if X.shape[1] > len(FEATURES) else ())
    obj = [s.get("variant", "key") for s in scenes]
    g = np.array([f"{o}/{s['seed']}" for o, s in zip(obj, scenes) for c in s["cands"]])
    go = np.array([o for o, s in zip(obj, scenes) for c in s["cands"]])
    print(f"{len(scenes)} scenes, {len(y)} candidates, {y.mean():.1%} held; scenes with any held "
          f"{sum(any(lab(c) for c in s['cands']) for s in scenes)}")
    old = None
    if args.compare:                                             # its own inputs (the key-only scorer: no loop features)
        sc = pickle.load(open(args.compare, "rb"))
        old = sc.predict_proba(np.array([score_input(c, sc.n_features_in_) for s in scenes for c in s["cands"]]))[:, 1]
    p = np.zeros(len(y))
    for tr, te in GroupKFold(len(set(obj)) if args.by_object else 5).split(X, y, go if args.by_object else g):
        p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    k, rng = 0, np.random.default_rng(0)
    tally = {}
    for o, s in zip(obj, scenes):
        cs, n = s["cands"], len(s["cands"])
        ps = p[k:k + n]
        k += n
        picks = {"fixed order": first_uncrowded(list(range(n)), cs), "scorer": int(np.argmax(ps)), "random": int(rng.integers(n))}
        if old is not None:
            picks["compared"] = int(np.argmax(old[k - n:k]))
        for name, i in picks.items():
            tally.setdefault((name, s["ring_state"]), []).append(lab(cs[i]))
            tally.setdefault((name, o), []).append(lab(cs[i]))
        tally.setdefault(("oracle", s["ring_state"]), []).append(any(lab(c) for c in cs))
        tally.setdefault(("oracle", o), []).append(any(lab(c) for c in cs))
    states = ("stand", "tilt", "flat")
    print(f"first pick succeeded ({args.label}), by ring state (held-out scenes):")
    names_t = ("fixed order", "random") + (("compared",) if old is not None else ()) + ("scorer", "oracle")
    for name in names_t:
        row = [f"{st} {sum(tally.get((name, st), []))}/{len(tally.get((name, st), []))}" for st in states]
        tot = [v for st in states for v in tally.get((name, st), [])]
        print(f"  {name:12s} " + ", ".join(row) + f", all {sum(tot)}/{len(tot)}")
    if len(set(obj)) > 1:
        print("by object" + (" (each held out)" if args.by_object else "") + ":")
        for o in dict.fromkeys(obj):
            print(f"  {o:20s} " + ", ".join(f"{name} {sum(tally[name, o])}/{len(tally[name, o])}"
                                            for name in names_t))
    from sklearn.metrics import roc_auc_score
    print(f"  held-out AUC {roc_auc_score(y, p):.3f}")
    m = model().fit(X, y)
    from sklearn.inspection import permutation_importance
    imp = permutation_importance(m, X, y, n_repeats=5, random_state=0, scoring="roc_auc").importances_mean
    print("  permutation importance (AUC drop): " + ", ".join(f"{f} {v:.3f}" for f, v in sorted(zip(names, imp), key=lambda t: -t[1])))
    if args.out:
        pickle.dump(m, open(args.out, "wb"))
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
