"""Insertion scorer: P(hung 5 s | the loop in the hand, an insertion that has a plan), trained on
loop_insert_data.py's runs (loop_hang.insert_features: the insertion's numbers, the loop's size and room around the
target, where the body, hand and TCP are at the hook; no object name). Reports, holding out whole objects (leave
one object out), how often each held state would hang:

    default     loop_hang.INSERT (hang_key's insertion), nothing else
    fallback    the first try with a plan in the fixed order (INSERT, then the random draws)
    random      the mean over the tries with a plan (a random one's expected success)
    scorer      the try with a plan the scorer rates highest
    oracle      any try with a plan

The features are recomputed from the kept loop and body (loop_hang.insert_features, data/loops/hook_pts.json).
Then fits on everything and saves the model (loop_hang_eval.py --insert-scorer).

    python loop_insert_score.py data/loops/insert_*.json --out data/loops/insert_scorer.pkl
"""
import argparse
import json
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from key_skill import ROOT
from loop_hang import INSERT, INSERT_FEATURES, hang_frames, insert_features, insertion, loop_geometry

DEFAULT = {k: round(v, 4) for k, v in INSERT.items()}


def model():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=15,
                                          l2_regularization=1.0, random_state=0)


def loop_of(s):
    return np.array(s["loop_hand_mm"]) / 1e3, np.array(s["body_hand_mm"]) / 1e3


def features(s, t, H):
    """insert_features for try t of held state s. The try's sign is relative to the curve normal as the run
    computed it (an SVD's, either way round); runs before 12-20 11:00 kept no normal, so the sign is the one whose
    hand pose at the hook matches the one kept in the try's features then (approach, closing: x[20:26])."""
    P, b = loop_of(s)
    ins = {**INSERT, **t["ins"]}
    A, _, n_hang = insertion(**ins)
    frames = hang_frames(P, b, A, n_hang, ins["shift"], ins["psi"])[3]
    if "normal" in s:
        sign = t["sign"] * int(np.sign(np.array(s["normal"]) @ loop_geometry(P)[1]))
    else:
        sign = min(frames, key=lambda fr: np.abs(np.r_[fr[0][:, 2], fr[0][:, 1]] - t["x"][20:26]).sum())[1]
    return insert_features(P, b, t["ins"], sign, s["hook"], H[s["hook"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default="after", help="after (hung 2 s at home), home5, home5_thr (threaded(), 5 s)")
    args = ap.parse_args()
    states = [s for f in args.data for s in json.load(open(f)) if s.get("tries")]
    rows = [(s["variant"], i, t) for i, s in enumerate(states) for t in s["tries"] if t["planned"]]
    H = {int(h): np.array(v) for h, v in json.load(open(ROOT / "data/loops/hook_pts.json")).items()}
    X = np.array([features(states[i], t, H) for _, i, t in rows])
    lab = lambda t: bool(t.get(args.label))
    y = np.array([lab(t) for _, _, t in rows], int)
    obj = np.array([o for o, _, _ in rows])
    sid = np.array([i for _, i, _ in rows])
    print(f"{len(states)} held states, {sum(len(s['tries']) for s in states)} tries, {len(rows)} planned, {y.mean():.1%} hung")
    p = np.zeros(len(y))
    for o in sorted(set(obj)):
        te = obj == o
        p[te] = model().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    print(f"held-out AUC {roc_auc_score(y, p):.3f}")
    rng = np.random.default_rng(0)
    tally = {}
    for i, s in enumerate(states):
        tr = s["tries"]
        planned = [j for j, t in enumerate(tr) if t["planned"]]
        k = np.flatnonzero(sid == i)                              # this state's planned rows, in try order
        hit = lambda j: j is not None and lab(tr[j])
        dflt = [j for j in planned if tr[j]["ins"] == DEFAULT]    # INSERT, with either sign hang_frames allows
        picks = {"default": dflt[0] if dflt else None,
                 "fallback": planned[0] if planned else None,
                 "random": None,
                 "scorer": planned[int(np.argmax(p[k]))] if planned else None}
        for name, j in picks.items():
            tally.setdefault((name, s["variant"]), []).append(hit(j))
        tally[("random", s["variant"])][-1] = np.mean([hit(j) for j in planned]) if planned else 0.0   # expected
        tally.setdefault(("oracle", s["variant"]), []).append(any(lab(t) for t in tr))
        tally.setdefault(("planned", s["variant"]), []).append(bool(planned))
    names = ("planned", "default", "fallback", "random", "scorer", "oracle")
    print(f"{'object':16s} {'states':>6s} " + " ".join(f"{n:>9s}" for n in names))
    for o in sorted({s['variant'] for s in states}) + ["all"]:
        get = lambda n: [v for (m, oo), vs in tally.items() if m == n and (oo == o or o == "all") for v in vs]
        print(f"{o:16s} {len(get('oracle')):6d} " + " ".join(f"{sum(get(n)):9.1f}" for n in names))
    m = model().fit(X, y)
    imp = permutation_importance(m, X, y, n_repeats=5, random_state=0, scoring="roc_auc")
    top = np.argsort(-imp.importances_mean)[:10]
    print("top features (in-sample permutation, AUC drop):", ", ".join(f"{INSERT_FEATURES[i]} {imp.importances_mean[i]:.3f}" for i in top))
    if args.out:
        pickle.dump(m, open(args.out, "wb"))
        print("saved", args.out)


if __name__ == "__main__":
    main()
