"""Paper figures from results/repair. usage: figures.py OUTDIR"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from anytimestream.repair import Timing
R, O = "results/repair/", sys.argv[1]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "lines.linewidth": 1.3, "legend.frameon": False, "pdf.fonttype": 42, "legend.fontsize": 7})
BL, OR, GR, RD, PU = "#0072B2", "#D55E00", "#666666", "#B2182B", "#009E73"


def fig(w=3.45, h=2.0, n=1):
    f, a = plt.subplots(1, n, figsize=(w, h)); return f, a


def timeline():
    d = json.load(open(R + "calib_1.5b.json"))
    best = None
    for r in d["traces"]:
        if r["temp"] is None and r["n"] >= 120 and 5 <= r["3"][:60].count("1") <= 7:
            best = r; break
    bad = np.array([c == "1" for c in best["3"]])[:60]; bad[0] = False
    tm = Timing(.13, .13, .01, 28); F, S, N = 4.0, 9.0, 60
    f, a = fig(h=2.1)
    xs, ys, vx, vy, bars, rej = probe(bad, F, S, N, tm)
    a.step(xs, ys, where="post", color=OR, label="drafted")
    a.step(vx, vy, where="post", color=BL, label="verified")
    t = np.arange(0, N + S); a.step(t, np.clip(np.floor(t - S) + 1, 0, N), where="post", color=GR, ls="--", label="read")
    a.plot([x for x, _ in rej], [y for _, y in rej], "x", color=RD, ms=4, label="repair")
    for i, (s, e) in enumerate(bars): a.plot([s, e], [-3 - 2 * (i % 2)] * 2, color=BL, lw=2.2, alpha=.6, solid_capstyle="butt")
    a.set_xlabel("time (reading periods)"); a.set_ylabel("token"); a.set_xlim(0, 45); a.set_ylim(-7, 62); a.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=4, columnspacing=1.0, handlelength=1.5)
    f.tight_layout(pad=.3); f.savefig(O + "/timeline.pdf")


def probe(bad, F, S, N, tm):
    """Frontiers over time, taken from the oracle's calls plus the simulator's clock."""
    xs, ys, vx, vy, bars, rej = [0], [1], [0], [1], [], []
    import anytimestream.repair as rp
    src = open(rp.__file__).read()
    src = src.replace("            res.drafts += 1\n", "            res.drafts += 1\n            P_('d', t, len(toks))\n")
    src = src.replace("                active = False\n                res.sweeps += 1", "                active = False\n                P_('b', start, t)\n                h0 = len(toks); r0 = res.rejections\n                res.sweeps += 1")
    src = src.replace("                if eos is not None and eos in toks[:v]:", "                P_('v', t, v, res.rejections > r0, len(toks))\n                if eos is not None and eos in toks[:v]:")
    ns = {"__name__": "probe"}
    def P_(k, *a):
        if k == "d": xs.append(a[0]); ys.append(a[1])
        elif k == "b": bars.append(a)
        else:
            vx.append(a[0]); vy.append(a[1])
            if a[2]: rej.append((a[0], a[1])); xs.append(a[0]); ys.append(a[3])
    ns["P_"] = P_
    import types; mod = types.ModuleType("probe"); mod.__dict__.update(ns); sys.modules["probe"] = mod
    exec(compile(src, "probe", "exec"), mod.__dict__)
    mod.simulate(rp.TraceOracle(bad), N, 1.0, S, tm, lambda s: F / tm.layers, W="auto", F0=F)
    return xs, ys, vx, vy, bars, rej


def overload():
    d = json.load(open(R + "overload_1.5b.json")); N = d["N"]
    A = {}
    for pi, F, fl, pn, c, l, dv, late, pause, longest, *_ in d["rows"] + json.load(open(R + "hold_1.5b.json"))["rows"]: A.setdefault((pn, fl, F), []).append((c / N, l / N, dv / N, late, pause, longest))
    Fs = [2, 4, 8, 16, 32]; g = lambda pn, fl, k: [100 * np.mean([r[k] for r in A[(pn, fl, F)]]) for F in Fs]
    f, a = fig(7.1, 1.95, 3)
    a[0].plot(Fs, g("hold", "steady", 3), "s-", color=GR, ms=3, label="hold"); a[0].plot(Fs, g("hold", "bursty", 3), "s--", color=GR, ms=3, mfc="w", label="hold, bursty")
    a[0].plot(Fs, g("repair", "steady", 3), "o-", color=BL, ms=3, label="ours"); a[0].plot(Fs, g("repair", "bursty", 3), "o--", color=BL, ms=3, mfc="w", label="ours, bursty")
    a[0].set_ylabel("late tokens (%)"); a[0].legend(loc="lower right", bbox_to_anchor=(1.02, .1), handlelength=1.8)
    a[1].plot(Fs, g("repair", "steady", 0), "o-", color=BL, ms=3, label="steady flash"); a[1].plot(Fs, g("repair", "bursty", 0), "o--", color=BL, ms=3, mfc="w", label="bursty flash")
    a[1].set_ylabel("certified before read (%)"); a[1].legend(); a[1].set_ylim(0, 103)
    dr = 100 * np.mean([r[2] for r in A[("draft", "refine", 0)]])
    a[2].axhline(dr, color=GR, ls=":", lw=1); a[2].text(2, dr + .25, "draft only", color=GR, fontsize=7)
    a[2].plot(Fs, g("refine", "refine", 2), "^-", color=OR, ms=3.5, label="refine"); a[2].plot(Fs, g("repair", "steady", 2), "o-", color=BL, ms=3, label="repair (ours)")
    a[2].set_ylabel("deviating tokens (%)"); a[2].legend(loc="lower right"); a[2].set_ylim(0, dr * 1.25)
    for i, x in enumerate(a):
        x.set_xscale("log", base=2); x.set_xticks(Fs); x.set_xticklabels(Fs); x.minorticks_off(); x.set_xlabel(f"flash sweep time $F$ (periods)\n({'abc'[i]})")
    f.tight_layout(pad=.4, w_pad=1.2); f.savefig(O + "/overload.pdf")


def startup():
    d = json.load(open(R + "conformal.json"))["limits"]["4"]
    F = [r["F"] for r in d]
    f, a = fig(h=1.9)
    a.plot(F, [r["curve"] for r in d], "-", color=GR, label="curve (Thm. 2)")
    a.plot(F, [r["replay"] for r in d], "-", color=BL, label="replay, all known (Thm. 3)")
    a.plot(F, [r["conf"] for r in d], "-", color=OR, label="conformal, 90% (Cor. 1)")
    a.set_xlabel("flash sweep time $F$ (periods)"); a.set_ylabel("start-up delay $S$ (periods)"); a.set_ylim(0, 60); a.set_xlim(.5, 5); a.legend(loc="upper left")
    f.tight_layout(pad=.3); f.savefig(O + "/startup.pdf")


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True)
    for fn in (sys.argv[2:] or ["timeline", "overload", "startup"]): globals()[fn]()
