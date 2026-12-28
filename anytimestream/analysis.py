"""Schedulability test for exact streaming (docs/REPAIR.md, Theorem 2).

Inputs: draft step m, sweep compute v0 + v1 per position, flash reads (a sweep reads for at most F
seconds, apart from excesses that add up to at most J), and a rejection curve alpha: tokens 1..n hold at most alpha(n)
positions where the draft disagrees with the full model. If the test passes, every token is
verified or repaired before it is consumed, so the reader sees exactly the full model's text.
"""
import numpy as np


def startup(alpha, W, F, J, P, m, v0, v1):
    """Smallest start-up delay S that the test accepts. alpha[n-1] bounds rejections in tokens 1..n."""
    a = np.asarray(alpha, float)
    n = np.arange(1, len(a) + 1)
    ok, bad = cycles(W, F, m, v0, v1)
    done = m * W + (n / (W + 1) + 1) * ok + a * bad + J
    return float(max(0.0, (done - n * P).max()))


def cycles(W, F, m, v0, v1):
    """Longest launch-to-launch time after a sweep without / with a rejection."""
    V = v0 + v1 * (W + 1)
    return V + max(F + m, (W + 1) * m), V + F + (W + 1) * m


def certify(alpha, P, S, F, J, m, v0, v1, windows=range(1, 65)):
    """Best window and its start-up need. Returns (accepted, W, S_needed)."""
    s, W = min((startup(alpha, W, F, J, P, m, v0, v1), W) for W in windows)
    return s <= S + 1e-9, W, s


def rate(W, F, rho, m, v0, v1):
    """Long-run seconds per certified token in the bound, for rejections at rate rho."""
    ok, bad = cycles(W, F, m, v0, v1)
    return ok / (W + 1) + rho * bad


def max_flash_time(P, rho, m, v0, v1):
    """Closed form: largest F with rate(W*) <= P (continuous window, drafting hidden behind reads)."""
    c = m + v1
    y = np.sqrt(P + m * (1 + rho)) - np.sqrt(c)
    return max(0.0, float(y * y / rho - v0 - m)) if P > v1 + rho * v1 and y > 0 else 0.0


def rejection_curve(traces, n, cover=1.0):
    """alpha(1..n) from calibration traces (bad[i]: draft disagrees at position i; position 0 is prefill).

    cover < 1 drops the traces with the highest rejection rates first, so the curve holds for at
    least that share of the calibration traces.
    """
    cs = [np.cumsum(np.asarray(t, int)[1:]) for t in traces]
    keep = sorted(cs, key=lambda c: c[-1] / len(c))[:int(np.ceil(cover * len(cs)))]
    out = np.zeros(n, int)
    for c in keep:
        c = c[:n]
        out[:len(c)] = np.maximum(out[:len(c)], c)
    return np.maximum.accumulate(out)


def conforms(bad, alpha):
    c = np.cumsum(np.asarray(bad, int)[1:])
    return bool((c <= alpha[:len(c)]).all())
