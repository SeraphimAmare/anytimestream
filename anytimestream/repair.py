"""Repair before the deadline: stall-free decoding with a RAM draft and a flash-streamed verifier.

Token t is due at  d_t = S + t * P  (a reader or a speech engine takes one token every P seconds).

* mandatory: a compressed copy of the model, resident in RAM, drafts token t in at most m seconds.
* optional:  the full model, streamed layer by layer from flash, checks a window of drafted tokens
  in one *sweep* and repairs the first wrong one, if that token has not been consumed yet.

Two resources: one compute unit, whose non-preemptive jobs are single layers (of a draft step or of a
sweep, so a sweep's layer can run between two layers of a draft), and one flash device that reads layers in order into `buffers` RAM slots. Because every sweep needs the same
weights, flash can prefetch the next sweep's first layers before its token window is known.

Dispatch rule (the gate). With n the next token not drafted yet, a verification job of length q may
start at time x only if   x + q + m' <= d_n,   with m' the time token n's draft still needs. Otherwise
the drafter runs. This is what makes the
stream stall-free for any flash behaviour (docs/REPAIR.md, Theorem 1).

`simulate` is a discrete-event model of that runtime. Token content comes from an oracle, so the
same code runs on recorded traces and on real models in the loop.
"""
import math
from dataclasses import dataclass, field

EPS = 1e-9


@dataclass
class Timing:
    m: float                 # seconds per draft step (all layers)
    v0: float                # fixed compute per sweep (all layers)
    v1: float                # compute per verified position (all layers)
    layers: int = 28
    buffers: int = 2         # RAM slots for streamed layers


@dataclass
class Result:
    shown: list
    status: list             # per token: "cert" | "late_ok" | "dev"
    ready: list              # when the displayed value of each token was first available
    sweeps: int = 0
    drafts: int = 0
    rejections: int = 0
    sweep_times: list = field(default_factory=list)
    windows: list = field(default_factory=list)

    def share(self, s):
        return sum(x == s for x in self.status) / len(self.status)


class TraceOracle:
    """Oracle for the exact regime: only knows where the draft disagrees with the full model.

    `bad[i]` is True when the draft's token i differs from the full model's, given the full model's
    prefix. Tokens are encoded as 0 (full model's token) and 1 (a wrong draft). Text drafted after a
    wrong token is treated as wrong-prefix text whose own errors follow the same trace.
    """

    def __init__(self, bad):
        self.bad = bad

    def first(self):
        return 0

    def draft(self, prefix):
        i = len(prefix)
        return int(self.bad[i]) if i < len(self.bad) else 0

    def target(self, prefix, v, e):
        return [0] * (e - v + 1)


def window_star(F, rho, m, v0, v1, lo=1, hi=64):
    """Window that minimises the per-token time bound (docs/REPAIR.md, Eq. 5)."""
    rho = max(rho, 1e-4)
    return int(min(hi, max(lo, round(math.sqrt((F + v0 + m) / (rho * (m + v1)))) - 1)))


def simulate(oracle, N, P, S, tm, read_time, W=8, mode="repair", skip_ahead=False, rho0=0.1,
             F0=None, eos=None):
    """Run one response of N tokens. Token 0 comes from the prompt's own (full-model) prefill at time 0.

    read_time(start) -> seconds to read one layer when the read starts at `start`.
    W: window (drafted tokens per sweep), or "auto" to track W* online.
    skip_ahead: also cover tokens that will be read before the sweep ends (ablation; no clear gain).
    mode: "repair"  show every token at its due time, repair until then (ours)
          "hold"    show a token only once verified (throughput-style flash speculative decoding)
          "ar"      hold with an empty window (one sweep per token)
    """
    L, K, m = tm.layers, tm.buffers, tm.m
    if mode == "ar":
        W = 0
    due = lambda i: S + i * P
    toks, ready = [oracle.first()], [0.0]
    status = ["cert"] + [None] * (N - 1)
    v, t = 1, 0.0
    active, e, start, w = False, 0, 0.0, 0
    left = 0                 # layers left in the draft step in progress (0: none)
    j, done = 0, {}          # j: global index of the next sweep-layer job
    fin_prev = 0.0
    fin = {}
    F_hat = F0 if F0 is not None else L * read_time(0.0)
    C_hat, rej, seen = F_hat + tm.v0, 2.0 * rho0 / 0.1, 20.0
    res = Result(toks, status, ready)
    draft_calls = 0

    def arrival(j):
        nonlocal fin_prev
        if j not in fin:
            s = max(fin_prev, done.get(j - K, 0.0))
            fin[j] = s + read_time(s)
            fin_prev = fin[j]
            fin.pop(j - 4 * L, None)
            done.pop(j - 4 * L, None)
        return fin[j]

    while v < N:
        h = len(toks)
        win = W if W != "auto" else window_star(F_hat, rej / seen, m, tm.v0, tm.v1)
        base = v
        if mode == "repair" and skip_ahead:
            base = max(v, math.ceil((t + C_hat - S) / P - EPS))
        goal = min(N, base + win)                       # drafted tokens wanted before a sweep starts
        cap = min(N, goal + win + 1) if win else v
        launch = active or h >= goal
        ww = w if active else max(0, goal - v)
        q = (tm.v0 + tm.v1 * (ww + 1)) / L
        arr = arrival(j) if launch else math.inf
        can_draft = h < N
        guard = due(h) - q - (left or L) * m / L if (can_draft and mode == "repair") else math.inf

        if launch and arr <= t + EPS and t <= guard + EPS:
            if not active:
                active, start, w, e = True, t, ww, v + ww
            t += q
            done[j] = t
            j += 1
            if j % L == 0:                              # sweep finished at time t
                active = False
                res.sweeps += 1
                res.sweep_times.append(t - start)
                res.windows.append(w)
                C_hat = 0.7 * C_hat + 0.3 * (t - start)
                F_hat = 0.7 * F_hat + 0.3 * max(0.0, t - start - tm.v0 - tm.v1 * (w + 1))
                preds = oracle.target(toks, v, e)
                for i, p in zip(range(v, e + 1), preds):
                    if i >= N:
                        break
                    seen += 1
                    if i < len(toks):
                        if toks[i] == p:
                            status[i] = "cert" if (mode != "repair" or t <= due(i) + EPS) else "late_ok"
                        elif mode == "repair" and due(i) < t - EPS:
                            status[i] = "dev"           # already consumed: record it and move on
                            rej += 1
                        else:
                            del toks[i:], ready[i:]
                            toks.append(p)
                            ready.append(t)
                            left = 0                # the draft in progress is stale
                            status[i] = "cert"
                            v = i + 1
                            rej += 1
                            res.rejections += 1
                            break
                    else:
                        toks.append(p)
                        ready.append(t)
                        left = 0
                        status[i] = "cert"
                    if mode != "repair":
                        ready[i] = t
                    v = i + 1
                if eos is not None and eos in toks[:v]:
                    N = toks.index(eos) + 1         # the verified text has ended
                    del status[N:]
        elif can_draft and (left or h < cap or t >= guard - EPS):
            left = left or L
            k = left                                # run layers until the sweep's next layer has arrived
            if launch and t < guard - EPS and arr > t:
                k = min(left, max(1, math.ceil((arr - t) * L / m - EPS)))
            elif launch and t < guard - EPS:
                k = 1
            left -= k
            t += k * m / L
            if left == 0:
                toks.append(oracle.draft(toks))
                ready.append(t)
                res.drafts += 1
        else:
            nxt = min(arr, guard)
            if not math.isfinite(nxt):
                raise RuntimeError("deadlock")
            t = max(nxt, t + EPS)
    res.shown = toks[:N]
    res.ready = ready[:N]
    return res


def playback(ready, P, S):
    """Late tokens and pauses for a consumer that waits when a token is not ready."""
    late, clock, pause, longest = 0, S, 0.0, 0.0
    for i, r in enumerate(ready):
        late += r > S + i * P + 1e-6
        gap = max(0.0, r - clock)
        pause += gap
        longest = max(longest, gap)
        clock = max(clock, r) + P
    return {"late": late / len(ready), "pause": pause, "longest": longest}
