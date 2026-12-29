"""Simulated flash: seconds (in periods) to read one layer."""
import random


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
