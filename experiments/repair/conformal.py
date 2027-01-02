import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from anytimestream.analysis import conformal_startup, rejection_curve, startup, trace_startup
from anytimestream.repair import Timing, TraceOracle, simulate

ROWS = [("0.5b", "4"), ("1.5b", "4")]
MISS = (.05, .1, .2)
REPS = 1000


def traces(size, bits):
    d = json.load(open(f"results/repair/calib_{size}.json"))
    out = []
    for r in d["traces"]:
        if r["temp"] is None:
            t = np.array([c == "1" for c in r[bits]])
            t[0] = False
            out.append(t)
    return out, d["layers"]


def study(size, bits, F, J, P, m, v0, v1, seed=0):
    tr, L = traces(size, bits)
    n = max(map(len, tr)) - 1
    windows = [W for W in range(1, 31) if (v0 + v1 * (W + 1)) / L + m <= W * P]
    replay = np.array([[trace_startup(t, W, F, J, P, m, v0, v1) for W in windows] for t in tr])
    rng = np.random.default_rng(seed)
    tune, cal = len(tr) // 5, (len(tr) - len(tr) // 5) // 2
    tm = Timing(m, v0, v1, L)
    memo = {}

    def exact(i, W, S):
        key = (i, W, round(S, 6))
        if key not in memo:
            memo[key] = all(s == "cert" for s in simulate(TraceOracle(tr[i]), len(tr[i]), P, S, tm, lambda s: F / L, W=W, F0=F).status)
        return memo[key]

    out = {"model": size, "bits": bits, "P": P, "F": F, "J": J, "m": m, "v0": v0, "v1": v1, "responses": len(tr), "calibration": cal, "test": len(tr) - tune - cal, "reps": REPS, "rows": []}
    splits = [rng.permutation(len(tr)) for _ in range(REPS)]
    curve, worst = [], []
    for p in splits[:200]:
        known = p[:tune + cal]
        alpha = rejection_curve([tr[i] for i in known], n)
        curve.append(min(startup(alpha, W, F, J, P, m, v0, v1) for W in windows))
        worst.append(replay[known].max(0).min())
    out["curve"], out["replay_worst"] = float(np.median(curve)), float(np.median(worst))
    for miss in MISS:
        S, cover, sim, win = [], [], [], []
        for k, p in enumerate(splits):
            a, b, c = p[:tune], p[tune:tune + cal], p[tune + cal:]
            w = int(np.argmin(np.quantile(replay[a], 1 - miss, axis=0)))
            s = conformal_startup(replay[b, w], miss)
            S.append(s)
            win.append(windows[w])
            cover.append(np.mean(replay[c, w] <= s + 1e-9))
            if k < 100:
                sim.append(np.mean([exact(i, windows[w], s) for i in c]))
        out["rows"].append({"miss": miss, "S": float(np.median(S)), "S_lo": float(np.quantile(S, .1)), "S_hi": float(np.quantile(S, .9)), "W": float(np.median(win)), "cover": float(np.mean(cover)), "sim_exact": float(np.mean(sim))})
    return out


def limits(size, bits):
    tr, L = traces(size, bits)
    m, v0, v1 = .12, .12, .01
    rng = np.random.default_rng(1)
    half = rng.permutation(len(tr))[:len(tr) // 2]
    alpha = rejection_curve([tr[i] for i in half], max(map(len, tr)) - 1)
    rows = []
    for F in np.arange(.5, 5.01, .25):
        R = np.array([[trace_startup(tr[i], W, F, 0, 1, m, v0, v1) for W in range(1, 31)] for i in half])
        w = int(np.argmin(np.quantile(R, .9, axis=0)))
        rows.append({"F": float(F), "curve": min(startup(alpha, W, F, 0, 1, m, v0, v1) for W in range(1, 31)), "replay": float(R.max(0).min()), "conf": conformal_startup(R[:, w], .1)})
    return rows


if __name__ == "__main__":
    res = {"settings": [], "limits": {}}
    for size, bits in ROWS:
        c = json.load(open(f"results/repair/certified_{size}.json"))
        k = c["certify"]
        v1 = c["st"]["v1"]
        v0 = k["V"] - v1 * (k["W"] + 1)
        res["settings"].append(study(size, bits, k["F"], k["J"], c["P"], k["m"], v0, v1))
    for size, bits in (("1.5b", "4"), ("1.5b", "3"), ("3b", "4")):
        res["settings"].append(study(size, bits, {"1.5b4": 3.5, "1.5b3": 1.8, "3b4": 2.5}[size + bits], 0., 1., .12, .12, .01))
    for b in "34":
        res["limits"][b] = limits("1.5b", b)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    for s in res["settings"]:
        print({k: v for k, v in s.items() if k != "rows"})
        for r in s["rows"]:
            print("   ", r)
    print(res["limits"]["4"])
