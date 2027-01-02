import json

import numpy as np
import pytest

from anytimestream.analysis import certify, conformal_startup, max_flash_time, max_flash_time_closed, measured_startup, rate, rejection_curve, startup, trace_startup
from anytimestream.repair import Timing, TraceOracle, playback, simulate


def rand_flash(rng):
    kind = rng.integers(3)
    base = rng.uniform(0.001, 0.4)
    def f(start):
        if kind == 0:
            return base
        if kind == 1:
            return base * (1 + rng.pareto(1.1))
        return base if rng.random() > 0.01 else 200.0        # reads that practically never return
    return f


class ToyModels:
    """Deterministic toy 'models' whose next token depends on the whole prefix."""
    def __init__(self, seed, err):
        self.seed, self.err = seed, err
    def _h(self, prefix, salt):
        return hash((self.seed, salt, tuple(prefix))) & 0xFFFFFFFF
    def first(self):
        return self._t([])
    def _t(self, prefix):
        return self._h(prefix, 1) % 50
    def draft(self, prefix):
        y = self._t(prefix)
        return y if self._h(prefix, 2) / 2**32 > self.err else (y + 1) % 50
    def target(self, toks, v, e):
        return [self._t(toks[:i]) for i in range(v, e + 1)]


@pytest.mark.parametrize("seed", range(150))
def test_no_stall_for_any_flash(seed):
    rng = np.random.default_rng(seed)
    P = 1.0
    m = rng.uniform(0.02, 1.0)                                # up to a fully loaded drafter
    tm = Timing(m=m, v0=rng.uniform(0, 1), v1=rng.uniform(0, 0.2), layers=int(rng.integers(1, 30)))
    S = m + rng.uniform(0, 5)
    W = "auto" if rng.random() < .3 else int(rng.integers(1, 20))
    o = ToyModels(seed, rng.uniform(0, 0.6))
    N = 60
    # bound the verification backlog so the test ends: a sweep cannot outlast the text forever
    r = simulate(o, N, P, S, tm, rand_flash(rng), W=W)
    assert playback(r.ready, P, S)["late"] == 0


@pytest.mark.parametrize("seed", range(100))
def test_labels_are_truthful(seed):
    """cert and late_ok tokens equal the full model's choice given the shown prefix; dev ones do not."""
    rng = np.random.default_rng(1000 + seed)
    o = ToyModels(seed, rng.uniform(0, 0.5))
    tm = Timing(m=0.1, v0=0.1, v1=0.02, layers=7)
    r = simulate(o, 80, 1.0, 2.0, tm, rand_flash(rng), W=int(rng.integers(1, 12)))
    for i, s in enumerate(r.status):
        assert (o._t(r.shown[:i]) == r.shown[i]) == (s != "dev")


@pytest.mark.parametrize("seed", range(300))
def test_certified_means_exact(seed):
    """Theorem 2: when the test passes, every token is certified before it is consumed."""
    rng = np.random.default_rng(5000 + seed)
    N, P = 200, 1.0
    m, v0, v1 = rng.uniform(.02, .3), rng.uniform(0, .5), rng.uniform(0, .05)
    rho_true = rng.uniform(.01, .25)
    bad = rng.random(N) < rho_true
    bad[0] = False
    F, L = rng.uniform(.2, 8), int(rng.integers(1, 30))
    alpha = rejection_curve([bad], N - 1)
    ok, W, S = certify(alpha, P, np.inf, F, 0.0, m, v0, v1, layers=L)
    if seed % 2:
        W = int(rng.integers(1, 20))                          # any window, not just the best one
        S = startup(alpha, W, F, 0.0, P, m, v0, v1)
    tm = Timing(m=m, v0=v0, v1=v1, layers=L)
    r = simulate(TraceOracle(bad), N, P, S, tm, lambda s: F / L, W=W)
    assert all(s == "cert" for s in r.status)


def test_closed_form_matches_search():
    for rho in (.03, .1, .2):
        F = max_flash_time(1.0, rho, .1, .1, .01)
        assert max_flash_time_closed(1.0, rho, .1, .1, .01) == pytest.approx(F, rel=.02)
        assert min(rate(W, F, rho, .1, .1, .01) for W in range(1, 200)) <= 1 + 1e-9


@pytest.mark.parametrize("seed", range(100))
def test_certified_means_exact_with_bursts(seed):
    """Same as above with reads that exceed F by a total of J."""
    rng = np.random.default_rng(9000 + seed)
    N, L, P = 150, int(rng.integers(1, 12)), 1.0
    m, v0, v1, F, W = rng.uniform(.02, .3), rng.uniform(0, .5), rng.uniform(0, .05), rng.uniform(.2, 5), int(rng.integers(1, 15))
    bad = np.zeros(N, bool)
    bad[rng.integers(1, N, int(rng.integers(0, 25)))] = True
    J = rng.uniform(0, 20)
    extra = {int(k): x for k, x in zip(rng.integers(0, 60 * L, 5), rng.dirichlet(np.ones(5)) * J)}
    calls = [0]
    def read(s):
        calls[0] += 1
        return F / L + extra.pop(calls[0], 0.0)
    S = startup(rejection_curve([bad], N - 1), W, F, J, P, m, v0, v1)
    r = simulate(TraceOracle(bad), N, P, S, Timing(m=m, v0=v0, v1=v1, layers=L), read, W=W, F0=F)
    assert all(s == "cert" for s in r.status)


@pytest.mark.parametrize("seed", range(400))
def test_replay_delay_is_exact(seed):
    rng = np.random.default_rng(20000 + seed)
    N, L, P = int(rng.integers(20, 200)), int(rng.integers(1, 30)), 1.0
    m, v0, v1, F, W = rng.uniform(.02, .6), rng.uniform(0, .5), rng.uniform(0, .05), rng.uniform(.1, 8), int(rng.integers(1, 20))
    if (v0 + v1 * (W + 1)) / L + m > W * P:
        W += 2
    bad = rng.random(N) < rng.choice([.02, .1, .3, .7])
    bad[0] = False
    J = rng.uniform(0, 15) if seed % 2 else 0.0
    extra = {int(k): x for k, x in zip(rng.integers(0, 60 * L, 5), rng.dirichlet(np.ones(5)) * J)}
    jitter, calls = rng.random() < .5, [0]
    def read(s):
        calls[0] += 1
        return F / L * (rng.random() if jitter else 1) + extra.pop(calls[0], 0.0)
    S = trace_startup(bad, W, F, J, P, m, v0, v1)
    assert S <= startup(np.cumsum(bad[1:].astype(int)), W, F, J, P, m, v0, v1) + 1e-9
    r = simulate(TraceOracle(bad), N, P, S, Timing(m=m, v0=v0, v1=v1, layers=L), read, W=W, F0=F)
    assert all(s == "cert" for s in r.status)


@pytest.mark.parametrize("seed", range(400))
def test_measured_times_delay_is_exact(seed):
    rng = np.random.default_rng(40000 + seed)
    N, L, P = int(rng.integers(20, 200)), int(rng.integers(1, 30)), 1.0
    m, v0, v1, W = rng.uniform(.02, .6), rng.uniform(0, .5), rng.uniform(0, .05), int(rng.integers(1, 20))
    if (v0 + v1 * (W + 1)) / L + m > W * P:
        W += 2
    bad = rng.random(N) < rng.choice([.02, .1, .3, .7])
    bad[0] = False
    layer = rng.uniform(.1, 6) / L * rng.pareto(rng.choice([1.5, 3, 8]), (N + 5, L))
    flat, calls = layer.ravel(), [-1]
    def read(s):
        calls[0] += 1
        return float(flat[min(calls[0], len(flat) - 1)])
    reads = layer.sum(1)
    S = measured_startup(bad, W, reads, P, m, v0 + v1 * (W + 1))
    assert S <= trace_startup(bad, W, reads.max(), 0.0, P, m, v0, v1) + 1e-9
    r = simulate(TraceOracle(bad), N, P, S, Timing(m=m, v0=v0, v1=v1, layers=L), read, W=W, F0=float(reads.mean()))
    assert all(s == "cert" for s in r.status)


def test_conformal_coverage():
    rng = np.random.default_rng(0)
    for miss in (.1, .2):
        hit = [rng.exponential(size=1)[0] <= conformal_startup(rng.exponential(size=30), miss) for _ in range(20000)]
        assert 1 - miss - .01 <= np.mean(hit) <= 1 - miss + 1 / 31 + .01
    assert conformal_startup([1.0, 2.0], .1) == float("inf")


@pytest.mark.parametrize("model", ["0.5b", "1.5b"])
def test_conformal_prototype_run(model):
    d = json.load(open(f"results/repair/conformal_run_{model}.json"))
    c, rows = d["certify"], [r for r in d["rows"] if "cert" in r]
    role = lambda k: [x for x in c["pool"] if x["role"] == k]
    need = [trace_startup([b == "1" for b in x["bad"]], c["W"], c["F"], c["J"], d["P"], c["m"], c["V"], 0.0) for x in role("cal")]
    assert [len(role(k)) for k in ("tune", "cal", "test")] == [24, 96, 40] and len(rows) == 40
    assert len({(x["set"], x["i"]) for x in c["pool"]}) == 160
    assert abs(conformal_startup(need, c["miss"]) - c["S"]) < 1e-9
    assert all(r["status"] == "c" * r["n"] and r["late"] == 0 for r in rows)
