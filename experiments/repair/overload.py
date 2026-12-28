"""Policies with the real models in the loop, across flash speeds. Times are in periods (P = 1).
usage: overload.py MODEL BITS OUT [NPROMPTS]"""
import random
from common import *
from anytimestream.repair import Timing, playback, simulate
name, bits, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
K = int(sys.argv[4]) if len(sys.argv) > 4 else 30
N, S = 192, 8.0
tok, net = load(name, (bits,))
eos = tok.eos_token_id
tm = Timing(m=0.12, v0=0.12, v1=0.01, layers=net.L)
cfgs = [(F, fl) for F in (2, 4, 8, 16, 32) for fl in ("steady", "bursty")]
POL = {"repair": dict(W="auto"), "repair-w6": dict(W=6), "repair-skip": dict(W="auto", skip_ahead=True), "hold": dict(W="auto", mode="hold")}


def flash(kind, F, L, seed):
    if kind == "steady":
        return lambda s: F / L
    r = random.Random(seed); st = {"slow": False, "t": 0.0}
    def f(s):                               # two states, mean dwell 20 and 7 periods, 4x slower when slow; same mean
        while st["t"] <= s:
            st["slow"] = not st["slow"]
            st["t"] += r.expovariate(1 / 7 if st["slow"] else 1 / 20)
        base = F / L / (20 / 27 + 4 * 7 / 27)
        return base * (4 if st["slow"] else 1)
    return f


rows, used = [], 0
for pi, (p, cat) in enumerate(prompts(tok, "mtbench", 80)):
    ref = generate(net, p, N, eos)
    if len(ref) < N:
        continue
    used += 1
    o = PairOracle(net, p, bits, maxlen=len(p) + N + 80)
    for F, fl in cfgs:
        for pn, kw in POL.items():
            r = simulate(o, N, 1.0, S, tm, flash(fl, F, net.L, pi), F0=F, **kw)
            pb = playback(r.ready, 1.0, S)
            rows.append([pi, F, fl, pn, r.status.count("cert"), r.status.count("late_ok"), r.status.count("dev"),
                         round(pb["late"], 4), round(pb["pause"], 2), round(pb["longest"], 2), r.sweeps, r.drafts, r.rejections])
    # refine-before-release: spend each token's slack on full-precision neurons (F/P -> fraction)
    for F in (0, 2, 4, 8, 16, 32):
        f = 0 if F == 0 else min(1.0, (1 - tm.m) / F)
        y = generate(net, p, N, None, bits, f if f else None)
        full = net.extend(p + y[:-1], KV(net, len(p) + N), 0, "full")[len(p) - 1:].argmax(-1).tolist()
        dev = sum(a != b for a, b in zip(y, full))
        rows.append([pi, F, "refine", "refine" if F else "draft", N - dev, 0, dev, 0, 0, 0, 0, N, 0])
    save(out, {"model": name, "bits": bits, "N": N, "S": S, "tm": vars(tm), "rows": rows})
    print(used, pi, [(r[1], r[2][0], r[3], r[4], r[6]) for r in rows if r[0] == pi and r[1] in (0, 8)], flush=True)
    if used == K:
        break
