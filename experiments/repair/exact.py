"""Schedulability test vs simulation on measured rejection traces. usage: exact.py CALIB.json OUT.json
Times in periods. Even prompts calibrate the curve; odd prompts test it."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from anytimestream.analysis import certify, conforms, max_flash_time, max_flash_time_closed, rejection_curve
from anytimestream.repair import Timing, TraceOracle, simulate
d = json.load(open(sys.argv[1]))
m, v0, v1, L = .12, .12, .01, d["layers"]
tm = Timing(m, v0, v1, L)
WS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 27, 33, 40)
out = {"model": d["model"], "bits": {}}


def exact(traces, F, S, W):
    return [all(s == "cert" for s in simulate(TraceOracle(t), len(t), 1.0, S, tm, lambda s: F / L, W=W, F0=F).status) for t in traces]


for temp in (None, .7):
    for b in ("2", "3", "4"):
        rows = [r for r in d["traces"] if r["temp"] == temp and r["n"] >= 64]
        if not rows:
            continue
        tr = [np.array([c == "1" for c in r[b]]) for r in rows]
        for t in tr: t[0] = False
        cal, tst = tr[::2], tr[1::2]
        rho = float(np.mean(np.concatenate(tr)))
        res = {"rho": rho, "n": len(tr), "tokens": int(sum(map(len, tr))), "F_star": max_flash_time(1.0, rho, m, v0, v1), "F_closed": max_flash_time_closed(1.0, rho, m, v0, v1), "grid": []}
        for cover in (1.0, .9):
            alpha = rejection_curve(cal, 255, cover)
            for S in (5, 10, 20, 40):
                lo = 0
                for F in np.arange(.1, 40, .1):
                    ok, w, _ = certify(alpha, 1.0, S, F, 0, m, v0, v1, WS, L)
                    if not ok: break
                    lo, W = float(F), w
                conf = [conforms(t, alpha) for t in tst]
                ex = exact(tst, lo, S, W) if lo else []
                def share(F):                                 # best window for this flash speed, all test responses
                    return max(np.mean(exact(tst, F, S, w)) for w in WS)
                a, z = 0.0, 40.0                              # bisect the largest F with `cover` of responses exact
                while z - a > .1:
                    c = (a + z) / 2
                    a, z = (c, z) if share(c) >= cover else (a, c)
                res["grid"].append({"cover": cover, "S": S, "F_cert": lo, "W": W if lo else None, "F_sim": a,
                                    "exact_test": float(np.mean(ex)) if ex else None, "conform": float(np.mean(conf)),
                                    "violations": int(sum(c and not e for c, e in zip(conf, ex)))})
        out["bits"][b + ("" if temp is None else "@0.7")] = res
        print(b, temp, flush=True); print( {k: v for k, v in res.items() if k != "grid"})
        for g in res["grid"]: print("   ", g)
os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
