"""Schedulability test for exact streaming (docs/REPAIR.md, Theorem 2).

Inputs: draft step m, sweep compute v0 + v1 per position, flash curve (any k consecutive sweeps read
for at most k*F + J seconds), and a rejection curve (the first n tokens hold at most b + rho*n
positions where the draft disagrees with the full model). If the test passes, every token is
verified or repaired before it is consumed, so the reader sees exactly the full model's text.
"""
import numpy as np


def rate(W, F, rho, m, v0, v1):
    """Upper bound on long-run seconds needed per certified token."""
    return (1.0 / W + rho) * (F + v0 + v1 * (W + 1)) + m * (1 + 2 * W * rho)


def startup(W, F, J, b, rho, m, v0, v1):
    """Start-up delay S that covers the bursts, given rate() <= P."""
    return (1 + b) * (F + v0 + v1 * (W + 1)) + J + 2 * m * W * (1 + b) + rate(W, F, rho, m, v0, v1)


def certify(P, S, F, J, curve, m, v0, v1, windows=range(1, 65)):
    """Smallest start-up over windows and curve points (rho, b). Returns (ok, best) ."""
    best = None
    for rho, b in curve:
        for W in windows:
            if rate(W, F, rho, m, v0, v1) <= P:
                s = startup(W, F, J, b, rho, m, v0, v1)
                if best is None or s < best["S"]:
                    best = {"S": s, "W": W, "rho": rho, "b": b}
    return best is not None and best["S"] <= S + 1e-12, best


def max_flash_time(P, rho, m, v0, v1):
    """Closed form: largest sustainable sweep read time F as S grows (continuous W)."""
    a, c = m + v1, 2 * m + v1                     # rate at W* = rho*G + a + 2*sqrt(rho*G*c), G = F+v0+v1
    if P <= a:
        return 0.0
    y = np.sqrt(c + P - a) - np.sqrt(c)
    return max(0.0, float(y * y / rho - v0 - v1))


def rejection_curve(traces, rhos, q=1.0):
    """b(rho): burst that covers a fraction q of calibration traces (q=1: all of them).

    traces: list of boolean arrays, bad[i] = draft disagrees at position i (position 0 is prefill).
    """
    out = []
    for r in rhos:
        need = []
        for bad in traces:
            c = np.cumsum(np.asarray(bad, float))
            need.append(max(0.0, float((c - r * np.arange(1, len(c) + 1)).max())))
        out.append((float(r), float(np.quantile(need, q, method="higher"))))
    return out
