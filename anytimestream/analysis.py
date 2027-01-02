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


def certify(alpha, P, S, F, J, m, v0, v1, windows=range(1, 65), layers=1):
    """Best window and its start-up need. Returns (accepted, W, S_needed).

    Windows that break Theorem 2's assumptions (m <= P and q + m <= W P) are skipped; the layer job
    length is q = (v0 + v1 (W + 1)) / layers.
    """
    fit = [W for W in windows if m <= P and (v0 + v1 * (W + 1)) / layers + m <= W * P]
    if not fit:
        return False, None, np.inf
    s, W = min((startup(alpha, W, F, J, P, m, v0, v1), W) for W in fit)
    return s <= S + 1e-9, W, s


def rate(W, F, rho, m, v0, v1):
    """Long-run seconds per certified token in the bound, for rejections at rate rho."""
    ok, bad = cycles(W, F, m, v0, v1)
    return ok / (W + 1) + rho * bad


def max_flash_time(P, rho, m, v0, v1, hi=512):
    """Largest F for which some integer window has rate(W) <= P (bisection; rate grows with F)."""
    ok = lambda F: min(rate(W, F, rho, m, v0, v1) for W in range(1, hi + 1)) <= P
    if m > P or not ok(0.0):
        return 0.0
    a, b = 0.0, P / rho + P * hi
    for _ in range(60):
        c = (a + b) / 2
        a, b = (c, b) if ok(c) else (a, c)
    return a


def max_flash_time_closed(P, rho, m, v0, v1):
    """Corollary 1: the same limit for a continuous window; valid when the result is >= W* m."""
    return float((np.sqrt(P + m * (1 + rho)) - np.sqrt(m + v1)) ** 2 / rho - v0 - m)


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


def trace_startup(bad, W, F, J, P, m, v0, v1):
    """Theorem 3: start-up delay after which one known response is exact.

    Replays the windows that the analysed policy uses on this response, and bounds every sweep start
    by the cycle times of Theorem 2. bad[i]: draft disagrees at position i; position 0 is prefill.
    """
    ok, rej = cycles(W, F, m, v0, v1)
    end = v0 + v1 * (W + 1) + F + m + J
    wrong = np.flatnonzero(np.asarray(bad, bool)[1:]) + 1
    N, v, start, need, k = len(bad), 1, W * m, 0.0, 0
    while v < N:
        need = max(need, start + end - v * P)
        while k < len(wrong) and wrong[k] < v:
            k += 1
        if k < len(wrong) and wrong[k] < v + W:
            v, start = int(wrong[k]) + 1, start + rej
        else:
            v, start = v + W + 1, start + ok
    return float(need)


def conformal_startup(scores, miss):
    """Start-up delay that a new exchangeable response needs with probability at least 1 - miss."""
    k = int(np.ceil((len(scores) + 1) * (1 - miss) - 1e-9))
    return float(np.sort(scores)[k - 1]) if k <= len(scores) else float("inf")


def measured_startup(bad, W, reads, P, m, V):
    """Theorem 4: start-up delay after which one served response is exact, from its own measured times.

    reads[k]: seconds that sweep k spent reading; m, V: longest draft step and sweep compute of this response.
    """
    wrong = np.flatnonzero(np.asarray(bad, bool)[1:]) + 1
    N, v, start, need, k, j = len(bad), 1, W * m, 0.0, 0, 0
    while v < N:
        r = reads[j]
        j += 1
        need = max(need, start + V + r + m - v * P)
        while k < len(wrong) and wrong[k] < v:
            k += 1
        if k < len(wrong) and wrong[k] < v + W:
            v, start = int(wrong[k]) + 1, start + V + r + (W + 1) * m
        else:
            v, start = v + W + 1, start + V + max(r + m, (W + 1) * m)
    return float(need)
