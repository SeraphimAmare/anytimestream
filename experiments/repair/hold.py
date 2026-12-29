"""Hold-until-verified baseline on recorded traces (it never shows an unverified token, so it needs no models).
usage: hold.py CALIB.json OVERLOAD.json OUT.json"""
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from anytimestream.repair import Timing, TraceOracle, playback, simulate
from flash import flash
c, o = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
N, S, tm = o["N"], o["S"], Timing(**o["tm"])
use = {r[0] for r in o["rows"]}
rows = []
for t in c["traces"]:
    if t["set"] != "mtbench" or t["temp"] is not None or t["i"] not in use or t["n"] < N:
        continue
    bad = np.array([x == "1" for x in t[str(o["bits"])]])[:N]; bad[0] = False
    for F in (2, 4, 8, 16, 32):
        for fl in ("steady", "bursty"):
            r = simulate(TraceOracle(bad), N, 1.0, S, tm, flash(fl, F, tm.layers, t["i"]), W="auto", F0=F, mode="hold")
            p = playback(r.ready, 1.0, S)
            rows.append([t["i"], F, fl, "hold", N, 0, 0, round(p["late"], 4), round(p["pause"], 2), round(p["longest"], 2)])
json.dump({"rows": rows}, open(sys.argv[3], "w"))
print(len({r[0] for r in rows}), "prompts")
