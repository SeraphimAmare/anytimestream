"""GSM8K accuracy of the text the reader actually sees. usage: gsm8k.py MODEL BITS OUT [NPROMPTS]"""
import re
from common import *
from anytimestream.repair import Timing, simulate
name, bits, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
K = int(sys.argv[4]) if len(sys.argv) > 4 else 100
N, S = 320, 8.0
tok, net = load(name, (bits,))
eos = tok.eos_token_id
tm = Timing(m=0.12, v0=0.12, v1=0.01, layers=net.L)


class EosOracle(PairOracle):
    def draft(self, t):
        return eos if t[-1] == eos else super().draft(t)
    def target(self, t, v, e):
        if eos in t[:e]:
            j = t.index(eos)
            return (super().target(t, v, j) if j >= v else []) + [eos] * (e - max(j, v - 1))
        return super().target(t, v, e)


def answer(y):
    s = tok.decode(y, skip_special_tokens=True).replace(",", "")
    m = re.findall(r"answer is[^\d\-]*(-?\d+(?:\.\d+)?)", s, re.I) or re.findall(r"-?\d+(?:\.\d+)?", s)
    return m[-1] if m else ""


ok = lambda y, a: answer(y) != "" and abs(float(answer(y)) - float(a)) < 1e-4
rows = []
for pi, (p, a) in enumerate(prompts(tok, "gsm8k", K)):
    row = {"i": pi, "full": ok(generate(net, p, N, eos), a), "draft": ok(generate(net, p, N, eos, bits), a)}
    o = EosOracle(net, p, bits, maxlen=len(p) + N + 80)
    for F in (8, 16, 32):
        r = simulate(o, N, 1.0, S, tm, lambda s: F / net.L, W="auto", F0=F, eos=eos)
        row[f"repair{F}"] = ok(r.shown, a)
        row[f"repair{F}_dev"] = r.status.count("dev")
        row[f"repair{F}_n"] = len(r.status)
        row[f"refine{F}"] = ok(generate(net, p, N, eos, bits, (1 - tm.m) / F), a)
    rows.append(row)
    save(out, {"model": name, "bits": bits, "rows": rows})
    if pi % 5 == 4:
        print(pi + 1, {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in row if k != "i" and "_" not in k}, flush=True)
