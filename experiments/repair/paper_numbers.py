"""Writes paper/numbers.tex and the tables from results/repair, so no number in the paper is typed by hand."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from anytimestream.analysis import conformal_startup, max_flash_time, trace_startup
R = "results/repair/"; load = lambda f: json.load(open(R + f)) if os.path.exists(R + f) else None
mac, W = {}, lambda f, s: open("paper/" + f, "w").write(s)
pc = lambda x, d=1: f"{100 * x:.{d}f}"

# Table: draft error rates
rows = []
for name, f in (("0.5B", "calib_0.5b.json"), ("1.5B", "calib_1.5b.json"), ("3B", "calib_3b.json")):
    d = load(f)
    if not d: continue
    T = [r for r in d["traces"] if r["temp"] is None]
    n = sum(r["n"] for r in T); par = d["ffn_bytes"] / 2
    cells = []
    for b in "234":
        rho = sum(r[b].count("1") for r in T) / n
        cells += [pc(rho)]
        mac[f"rho{name.replace('.', '').replace('0', 'Z').replace('5', 'F').replace('1', 'O').replace('3', 'T')}{'xxTHF'[int(b)]}"] = pc(rho)
    r4 = sum(r["4"].count("1") for r in T) / n; r3 = sum(r["3"].count("1") for r in T) / n
    rows.append(f"{name} & {d['ffn_bytes'] / 1e9:.2f} & {par * (3 + 19 / 32) / 8 / 1e9:.2f} / {par * (4 + 20 / 32) / 8 / 1e9:.2f} & " + " & ".join(cells) +
                f" & {max_flash_time(1, r3, .12, .12, .01):.1f} / {max_flash_time(1, r4, .12, .12, .01):.1f} \\\\")
    mac["toks" + {"0.5B": "S", "1.5B": "M", "3B": "L"}[name]] = f"{n:,}".replace(",", "{,}")
W("tab_rho.tex", "\n".join(rows) + "\n")
d = load("calib_1.5b.json"); T = [r for r in d["traces"] if r["temp"]]
for b in "34": mac["samp" + {"3": "H", "4": "F"}[b]] = pc(sum(r[b].count("1") for r in T) / sum(r["n"] for r in T))
for kind in ("gsm8k", "mtbench"):
    t = [r for r in d["traces"] if r["set"] == kind and r["temp"] is None]
    mac["rho" + ("Math" if kind == "gsm8k" else "Chat")] = pc(sum(r["3"].count("1") for r in t) / sum(r["n"] for r in t))
t = [r for r in d["traces"] if r["temp"] is None]; mac["selfmis"] = f"{100 * sum(r['full'].count('1') for r in t) / sum(r['n'] for r in t):.2f}"

# Table: test vs simulation
e = load("exact_1.5b.json"); rows = []; viol = tot = 0; ratios = []
for k, v in e["bits"].items():
    for g in v["grid"]:
        viol += g["violations"]; tot += 1
        if g["cover"] == 1.0 and k in ("3", "4"): ratios.append(g["F_cert"] / g["F_sim"])
for S in (5, 10, 20, 40):
    c = []
    for b in "34":
        g = [g for g in e["bits"][b]["grid"] if g["cover"] == 1.0 and g["S"] == S][0]; c += [f"{g['F_cert']:.1f}", f"{g['F_sim']:.1f}", str(g["W"])]
    rows.append(f"{S} & " + " & ".join(c) + " \\\\")
W("tab_exact.tex", "\n".join(rows) + "\n")
mac.update(viol=str(viol), nset=str(tot), ratlo=pc(min(ratios), 0), rathi=pc(max(ratios), 0), minexact=pc(min(g["exact_test"] for v in e["bits"].values() for g in v["grid"] if g["exact_test"] is not None), 0),
           conflo=pc(min(g["conform"] for b in "34" for g in e["bits"][b]["grid"] if g["cover"] == 1), 0), confhi=pc(max(g["conform"] for b in "34" for g in e["bits"][b]["grid"] if g["cover"] == 1), 0))

# Overload
o, h = load("overload_1.5b.json"), load("hold_1.5b.json"); N = o["N"]
mean = lambda sel, k, rows: float(np.mean([r[k] for r in rows if sel(r)]))
nm = {2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "Thirtytwo"}
for F, n in nm.items():
    s = lambda r: r[1] == F and r[2] == "steady"
    mac["cert" + n] = pc(mean(s, 4, o["rows"]) / N, 0); mac["dev" + n] = pc(mean(s, 6, o["rows"]) / N); mac["ref" + n] = pc(mean(lambda r: r[1] == F and r[2] == "refine", 6, o["rows"]) / N)
    mac["hlate" + n] = pc(mean(s, 7, h["rows"]), 0); mac["hpause" + n] = f"{mean(s, 8, h['rows']):.0f}"
mac["draftdev"] = pc(mean(lambda r: r[3] == "draft", 6, o["rows"]) / N); mac["nprompt"] = str(len({r[0] for r in o["rows"]}))
mac["maxlate"] = pc(max(r[7] for r in o["rows"]), 0)
def boot(F, B=10000):
    P = sorted({r[0] for r in o["rows"]}); g = lambda pn, fl: np.array([[r[6] for r in o["rows"] if r[0] == p and r[1] == F and r[3] == pn and r[2] == fl][0] for p in P]) / N
    x = g("repair", "steady") - g("refine", "refine"); i = np.random.default_rng(0).integers(0, len(x), (B, len(x))); q = np.quantile(x[i].mean(1), [.025, .975]); return x.mean(), *q
for F, n in nm.items():
    a, l, u = boot(F); mac["diff" + n] = f"${100 * a:+.1f}$ ($[{100 * l:+.1f},{100 * u:+.1f}]$)"

# Wall clock
rows = []; tl = tr = 0; mx = 0
for b, f in (("3", "runtime_1.5b.json"), ("4", "runtime_1.5b_4bit.json")):
    d = load(f)
    for c in ("quiet", "interference"):
        for m in ("hold", "repair"):
            q = [r for r in d["rows"] if r["cond"] == c and r["mode"] == m and "cert" in r]; s = [x for r in d["rows"] if r["cond"] == c and r["mode"] == m and "sweep_read" in r for x in r["sweep_read"]]
            g = lambda k: float(np.mean([r[k] for r in q]))
            if m == "repair": tl += sum(round(r["late"] * d["N"]) for r in q); tr += len(q) * d["N"]
            key = "xxxTF"[int(b)] + c[0].upper() + m[0].upper()
            mac["rt" + key + "late"], mac["rt" + key + "pause"] = pc(g("late"), 0), f"{g('pause'):.1f}"
            mac["rt" + key + "cert"], mac["rt" + key + "dev"] = pc(g("cert") / d["N"], 0), pc(g("dev") / d["N"])
            mac["rt" + key + "read"] = f"{np.median(s):.2f}"
            rows.append(f"{b if m == 'hold' and c == 'quiet' else ''} & {c if m == 'hold' else ''} & {'hold' if m == 'hold' else chr(92) + 'sys{}'} & {np.median(s):.2f} & {pc(g('late'), 0)} & {g('pause'):.1f} & " +
                        (f"{pc(g('cert') / d['N'], 0)} & {pc(g('dev') / d['N'])}" if m == "repair" else "-- & 0") + " \\\\")
    rows.append("\\midrule" if b == "3" else "")
    if b == "3": mac.update(rtm=f"{1e3 * d['st']['m']:.0f}", rtS=f"{d['S']:.1f}", rtn=str(max(r.get('i', 0) for r in d['rows']) + 1), rtV=f"{1e3 * d['st']['v0']:.0f}")
    jobs = [((r["sweeps"] + r["drafts"]) * 28, r["over_layer"] + r["over_draft"]) for r in d["rows"] if "cert" in r]; mac["over" + "xxxTF"[int(b)]] = pc(sum(x[1] for x in jobs) / sum(x[0] for x in jobs))
    mac["overmax" + "xxxTF"[int(b)]] = f"{max(r['over_max'] for r in d['rows'] if 'cert' in r):.1f}"
W("tab_rt.tex", "\n".join(rows) + "\n"); mac.update(rtlate=str(tl), rttok=f"{tr:,}".replace(",", "{,}"))

# Certified runs
rows = []
for name, f in (("0.5B", "certified_0.5b.json"), ("1.5B", "certified_1.5b.json")):
    d = load(f)
    if not d: continue
    c, q = d["certify"], [r for r in d["rows"] if "cert" in r]; s = [x for r in d["rows"] if "sweep_read" in r for x in r["sweep_read"]]
    rows.append(f"{name} & {d['P']:.1f} & {np.median(s):.2f} / {max(s):.2f} & {c['F']:.2f} & {c['W']} & {c['S']:.1f} & {len(q)} & {pc(sum(r['cert'] for r in q) / (len(q) * d['N']))} \\\\")
    k = {"0.5B": "S", "1.5B": "M"}[name]
    mac.update({"cS" + k: f"{c['S']:.1f}", "cN" + k: str(len(q)), "cAll" + k: str(sum(r["cert"] == d["N"] for r in q)), "cCert" + k: pc(sum(r["cert"] for r in q) / (len(q) * d["N"])),
                "cV" + k: f"{1e3 * max(r['V_max'] for r in q):.0f}", "cVb" + k: f"{1e3 * c['V']:.0f}", "cm" + k: f"{1e3 * max(r['m_max'] for r in q):.0f}", "cmb" + k: f"{1e3 * c['m']:.0f}", "cR" + k: f"{max(s):.2f}", "cF" + k: f"{c['F']:.2f}"})
W("tab_cert.tex", "\n".join(rows) + "\n")
cf = load("conformal.json"); by = {"S": cf["settings"][0], "M": cf["settings"][1]}; rows = []
rows.append("Curve (Thm.~\\ref{thm:exact}) & all known & " + " & ".join(f"{by[k]['curve']:.1f} & --" for k in "SM") + " \\\\")
rows.append("Replay (Thm.~\\ref{thm:replay}) & all known & " + " & ".join(f"{by[k]['replay_worst']:.1f} & --" for k in "SM") + " \\\\")
for j, miss in enumerate((.05, .1, .2)):
    r = [by[k]["rows"][j] for k in "SM"]
    rows.append(f"Conformal (Cor.~\\ref{{cor:conf}}) & {100 * (1 - miss):.0f}\\% & " + " & ".join(f"{x['S']:.1f} & {pc(x['cover'])}\\%" for x in r) + " \\\\")
W("tab_conf.tex", "\n".join(rows) + "\n")
for k, x in by.items():
    n = x["rows"][1]
    mac.update({"cfScurve" + k: f"{x['curve']:.1f}", "cfSnin" + k: f"{n['S']:.1f}", "cfN" + k: str(x["responses"]), "cfReplay" + k: f"{x['curve'] / x['replay_worst']:.1f}", "cfGain" + k: f"{x['curve'] / n['S']:.1f}", "cfSim" + k: pc(n["sim_exact"], 0)})
rows = []
for name, f in (("0.5B", "conformal_run_0.5b.json"), ("1.5B", "conformal_run_1.5b.json")):
    d = load(f); c, P, L = d["certify"], d["P"], {"0.5B": 24, "1.5B": 28}[name]
    q = [r for r in d["rows"] if "cert" in r]; s = [x for r in d["rows"] if "sweep_read" in r for x in r["sweep_read"]]
    live = [[i in set(r["rej_at"]) for i in range(r["n"])] for r in q]
    cover = sum(trace_startup(t, c["W"], c["F"], c["J"], P, c["m"], c["V"], 0.0) <= c["S"] for t in live)
    mx = dict(F=max(s), m=max(r["m_max"] for r in q), V=max(r["V_max"] for r in q))
    bad = lambda role: [[x == "1" for x in y["bad"]] for y in c["pool"] if y["role"] == role]
    need = lambda T, w: [trace_startup(t, w, mx["F"], mx["F"], P, mx["m"], mx["V"], 0.0) for t in T]
    w = min((w for w in range(1, 31) if mx["V"] / L + mx["m"] <= w * P), key=lambda w: np.quantile(need(bad("tune"), w), 1 - c["miss"]))
    wide = conformal_startup(need(bad("cal"), w), c["miss"])
    ex = sum(r["cert"] == r["n"] for r in q); over = sum(x > c["F"] for x in s)
    rows.append(f"{name} & {P:.1f} & {c['W']} & {c['S_curve']:.1f} & {c['S']:.1f} & {ex} / {len(q)} & {cover} / {len(q)} & {pc(over / len(s), 0)}\\% \\\\")
    k = {"0.5B": "S", "1.5B": "M"}[name]
    mac.update({"lvS" + k: f"{c['S']:.1f}", "lvCurve" + k: f"{c['S_curve']:.1f}", "lvGain" + k: f"{c['S_curve'] / c['S']:.1f}", "lvExact" + k: str(ex), "lvN" + k: str(len(q)), "lvTok" + k: f"{sum(r['n'] for r in q):,}".replace(",", "{,}"),
                "lvMiss" + k: str(len(q) - cover), "lvOver" + k: pc(over / len(s), 0), "lvF" + k: f"{c['F']:.2f}", "lvR" + k: f"{max(s):.2f}", "lvm" + k: f"{1e3 * c['m']:.0f}", "lvmx" + k: f"{1e3 * mx['m']:.0f}", "lvWide" + k: f"{wide:.1f}",
                "lvLate" + k: str(sum(r["late"] > 0 for r in q)), "lvLow" + k: str(int(100 * .05 ** (1 / len(q)))) if ex == len(q) else "??"})
W("tab_live.tex", "\n".join(rows) + "\n")
jt = load("joint.json"); rows = []
for k, n in (("S", "0.5b"), ("M", "1.5b")):
    x = jt[n]; a, b = x["rows"]
    mac.update({"jtS" + k: f"{a['own']['S']:.1f}", "jtWorst" + k: f"{a['worst']['S']:.1f}", "jtGain" + k: f"{a['worst']['S'] / a['own']['S']:.1f}", "jtAbove" + k: str(x["above_used"]), "jtClose" + k: f"{1e3 * x['closest']:.0f}"})
mac.update(jtSame=str(sum(x["same_sweeps"] for x in jt.values())), jtSweeps=f"{sum(x['sweeps'] for x in jt.values()):,}".replace(",", "{,}"), jtLong=str(sum(x["longer_than_bound"] for x in jt.values())))
for j in (0, 1):
    for key, label in (("worst", "safe bounds"), ("own", "measured times")):
        rows.append(f"{100 * (1 - jt['0.5b']['rows'][j]['miss']):.0f}\\% & {label} & " + " & ".join(f"{r['S']:.1f} & {r['lo']:.1f}--{r['hi']:.1f} & {pc(r['cover'])}\\%" for r in (jt[n]["rows"][j][key] for n in ("0.5b", "1.5b"))) + " \\\\")
W("tab_joint.tex", "\n".join(rows) + "\n")
W("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(mac.items())))
print(open("paper/numbers.tex").read()); [print(f, "\n" + open("paper/" + f).read()) for f in ("tab_rho.tex", "tab_exact.tex", "tab_rt.tex", "tab_cert.tex", "tab_conf.tex", "tab_live.tex", "tab_joint.tex")]
