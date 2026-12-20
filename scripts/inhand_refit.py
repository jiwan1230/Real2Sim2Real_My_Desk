"""Run from data/loops/. Re-fit the stored hook measurements (hangR_*.json, branch R and T, measure[*]["data"]) with other models:
the free turn about the closing axis only or also the wire ("pinch"), the tilt SD; report the error to the truth
of the prior, the fit, and what each gate would use. Also the true in-hand turn's axis (turned)."""
import glob, json, sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import inhand_fit as hf

rows, turned = [], []
for fn in sys.argv[1:]:
    for r in json.load(open(fn)):
        for b in ("R", "T"):
            x = r.get(b) or {}
            for j, mm in enumerate(x.get("measure") or []):
                if b == "R" and "turned" in mm:
                    turned.append((r["variant"], mm["turned"]))
                if "data" not in mm or (b == "T" and j == 0):          # T's first measure repeats R's
                    continue
                dd = {k: np.array(v) for k, v in mm["data"].items()}
                cam = (dd["K"], dd["Rc"], dd["tc"])
                row = dict(v=r["variant"], seed=r["seed"], b=b, j=j, prior=hf.inhand_error(dd["P0"], dd["P_true"]))
                rms0 = hf.rms_px(cam, dd["p"], dd["R"], dd["P0"], dd["Q"])
                for name, free, tsd in (("C10", "closing", 10), ("P10", "pinch", 10)):
                    hf.TILT_SD = np.radians(tsd)
                    xx, rms = hf.fit(cam, dd["p"], dd["R"], dd["P0"], dd["Q"], free)
                    E, _ = hf.axes(dd["P0"], free)
                    row[name] = dict(err=hf.inhand_error(hf.move(xx, dd["P0"]), dd["P_true"]), gain=rms0 - rms,
                                     rot=np.round(np.degrees(E @ xx[:3]), 1).tolist(), rms=rms)
                hf.TILT_SD = np.radians(10)
                row["rms0"] = rms0
                rows.append(row)
print(f"{len(rows)} measurements")
if turned:
    t = [x for _, x in turned if x.get("deg", 0) >= 5]
    print(f"true turn during the carry (>= 5 deg, {len(t)} of {len(turned)}): axis from the wire "
          f"{np.median([x['from_wire_deg'] for x in t]):.0f} deg median, from the closing axis "
          f"{np.median([x['from_closing_deg'] for x in t]):.0f}")
    print("   closer to the wire:", sum(x["from_wire_deg"] < x["from_closing_deg"] for x in t), "of", len(t))
for name in ("C10", "P10"):
    for g in (0.0, 3.0, 6.0):
        use = [r[name]["gain"] >= g for r in rows]
        e = [r[name]["err"]["curve_mm"] if u else r["prior"]["curve_mm"] for r, u in zip(rows, use)]
        n = [r[name]["err"]["normal_deg"] if u else r["prior"]["normal_deg"] for r, u in zip(rows, use)]
        print(f"{name} gate {g:3.0f}px used {sum(use):3d}/{len(rows)}  curve mm median {np.median(e):5.2f} mean {np.mean(e):5.2f}"
              f"  normal deg median {np.median(n):5.1f} mean {np.mean(n):5.1f}")
pe = [r["prior"]["curve_mm"] for r in rows]; pn = [r["prior"]["normal_deg"] for r in rows]
print(f"prior                       curve mm median {np.median(pe):5.2f} mean {np.mean(pe):5.2f}  normal deg median {np.median(pn):5.1f} mean {np.mean(pn):5.1f}")
if "-v" in sys.argv[0:1] or True:
    for r in rows:
        print(r["v"][:12], r["seed"], r["b"], r["j"], "prior", r["prior"]["curve_mm"], r["prior"]["normal_deg"],
              "| C10", r["C10"]["err"]["curve_mm"], r["C10"]["err"]["normal_deg"], round(r["C10"]["gain"], 1), r["C10"]["rot"],
              "| P10", r["P10"]["err"]["curve_mm"], r["P10"]["err"]["normal_deg"], round(r["P10"]["gain"], 1), r["P10"]["rot"])
