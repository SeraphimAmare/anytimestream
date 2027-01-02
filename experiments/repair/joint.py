import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from anytimestream.analysis import conformal_startup, measured_startup, trace_startup

REPS, CAL = 10000, 30


def served(d):
    rows = [r for r in d["rows"] if "cert" in r]
    reads = [x for r in d["rows"] if "sweep_read" in r for x in r["sweep_read"]]
    at, out = 0, []
    for r in rows:
        k = reads[at:at + r["sweeps"]]
        at += r["sweeps"]
        out.append({"bad": [i in set(r["rej_at"]) for i in range(r["n"])], "reads": k + [reads[-1]] * (r["sweeps"] - len(k)), "missing": r["sweeps"] - len(k), "m": r["m_max"], "V": r["V_max"], "slen": r["slen"], "wins": r["wins"]})
    return out, reads


def replayed_sweeps(x, W):
    wrong = [i for i, b in enumerate(x["bad"]) if b and i]
    v, n = 1, 0
    while v < len(x["bad"]):
        hit = [i for i in wrong if v <= i < v + W]
        v, n = (hit[0] + 1 if hit else v + W + 1), n + 1
    return n


def study(d):
    c, P = d["certify"], d["P"]
    rs, reads = served(d)
    W = c["W"]
    own = np.array([measured_startup(x["bad"], W, x["reads"], P, x["m"], x["V"]) for x in rs])
    F, m, V = max(reads), max(x["m"] for x in rs), max(x["V"] for x in rs)
    worst = np.array([trace_startup(x["bad"], W, F, 0.0, P, m, V, 0.0) for x in rs])
    gap = [s - (r + x["V"] + x["m"]) for x in rs for s, r in zip(x["slen"], x["reads"])]
    out = {"W": W, "P": P, "responses": len(rs), "calibration": CAL, "reps": REPS, "missing_reads": sum(x["missing"] for x in rs),
           "same_sweeps": sum(replayed_sweeps(x, W) == len(x["slen"]) for x in rs), "sweeps": len(gap), "longer_than_bound": sum(g > 0 for g in gap), "closest": float(-max(gap)),
           "own": own.tolist(), "above_used": int((own > c["S"]).sum()), "rows": []}
    rng = np.random.default_rng(0)
    splits = [rng.permutation(len(rs)) for _ in range(REPS)]
    for miss in (.1, .2):
        row = {"miss": miss}
        for name, need in (("own", own), ("worst", worst)):
            S = np.array([conformal_startup(need[p[:CAL]], miss) for p in splits])
            row[name] = {"S": float(np.median(S)), "lo": float(np.quantile(S, .1)), "hi": float(np.quantile(S, .9)), "cover": float(np.mean([np.mean(need[p[CAL:]] <= s + 1e-9) for p, s in zip(splits, S)]))}
        out["rows"].append(row)
    return out


if __name__ == "__main__":
    res = {k: study(json.load(open(f"results/repair/conformal_run_{k}.json"))) for k in ("0.5b", "1.5b")}
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    for k, v in res.items():
        print(k, {a: b for a, b in v.items() if a not in ("own", "rows")})
        for r in v["rows"]:
            print("  ", r)
