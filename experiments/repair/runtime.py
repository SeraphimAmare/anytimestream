"""Wall-clock runtime: FFN weights are really read from disk (O_DIRECT) while tokens are due in real time.
usage: runtime.py MODEL BITS OUT PERIOD_S [NPROMPTS] [--dir DIR] [--certify CALIB.json | --conformal MISS]
--certify: take window and start-up delay from the schedulability test (rejection curve from CALIB's traces of other
prompts, timing bounds measured here), run with them, and check that every token is certified.
--conformal: record 160 responses, shuffle them, pick the window on 24 and the start-up delay on 96 (Corollary 1), then
serve NPROMPTS of the remaining 40, each to its end, at most 256 tokens."""
import random, subprocess, threading
import numpy as np
from common import *
from anytimestream.repair import playback, window_star
name, bits, out, P = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4])
KP = int(sys.argv[5]) if len(sys.argv) > 5 else 10
D = sys.argv[sys.argv.index("--dir") + 1] if "--dir" in sys.argv else "/content"
CONF = float(sys.argv[sys.argv.index("--conformal") + 1]) if "--conformal" in sys.argv else None
N, BLK, CH = 256 if CONF else 160, 4096, 8 << 20
tok, net = load(name, (bits,))
eos, L = tok.eos_token_id, net.L
if CONF:
    pool = []
    for kind in ("gsm8k", "mtbench"):
        for i, (p, _) in enumerate(prompts(tok, kind, 80)):
            y = generate(net, p, N, eos)
            with torch.inference_mode():
                lg = net.extend(p + y[:-1], KV(net, len(p) + N), 0, bits)[len(p) - 1:]
            pool.append({"set": kind, "i": i, "n": len(y), "bad": "".join(str(int(a != b)) for a, b in zip(lg.argmax(-1).tolist(), y)), "p": p})
            if i % 20 == 0: print("recorded", kind, i, flush=True)
    random.Random(0).shuffle(pool)
    for k, x in enumerate(pool): x["role"] = "tune" if k < 24 else "cal" if k < 120 else "test"
path = os.path.join(D, "ffn.bin")
shapes = [w.shape for w in net.ffn["full"][0]]
size = net.ffn_bytes[0]
slot = (size + BLK - 1) // BLK * BLK
with open(path, "wb") as f:
    for l in range(L):
        b = b"".join(w.cpu().numpy().tobytes() for w in net.ffn["full"][l])
        f.write(b + b"\0" * (slot - len(b)))
    f.flush(); os.fsync(f.fileno())
net.ffn["full"] = None                                   # from here on, full FFN weights exist only on disk
torch.cuda.empty_cache()


class Reader(threading.Thread):
    """Reads layers 0..L-1, 0..L-1, ... into two slots; layer jobs wait on `ready`."""
    def __init__(self):
        super().__init__(daemon=True)
        self.fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        raw = [torch.empty(slot + BLK, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.buf = [r[(-r.data_ptr()) % BLK:][:slot] for r in raw]     # pinned and page-aligned for O_DIRECT
        self.cs = torch.cuda.Stream()
        self.dst = [torch.empty(size // 2, dtype=torch.float16, device="cuda") for _ in range(2)]
        self.free, self.cv, self.w, self.times, self.io, self.stop = threading.Semaphore(2), threading.Condition(), {}, [], [], False
    def run(self):
        j = 0
        while not self.stop:
            self.free.acquire()
            t = time.perf_counter(); mv = memoryview(self.buf[j % 2].numpy()); off = (j % L) * slot; got = 0
            while got < slot:
                got += os.preadv(self.fd, [mv[got:min(slot, got + CH)]], off + got)
            t_io = time.perf_counter()
            a = self.dst[j % 2]
            with torch.cuda.stream(self.cs):                            # own stream: does not block compute jobs
                a.copy_(self.buf[j % 2][:size].view(torch.float16), non_blocking=True)
            self.cs.synchronize()
            self.io.append(t_io - t)
            ws, k = [], 0
            for s in shapes:
                ws.append(a[k:k + s[0] * s[1]].view(s)); k += s[0] * s[1]
            self.times.append(time.perf_counter() - t)
            with self.cv:
                self.w[j] = ws; self.cv.notify()
            j += 1


@torch.inference_mode()
def serve(rd, js, p, first, mode, S, mb, qb, st):
    """One response. js[0]: next global layer job. mb, qb(w): safe bounds on draft and layer-job times."""
    kd, kt = KV(net, len(p) + N + 80), KV(net, len(p) + N + 80)
    net.extend(p, kd, 0, bits, last_only=True)
    kt.t[:, :, :, :len(p)] = first[1][:, :, :, :len(p)]
    n = N; rej_at = []
    toks, status, ready, v, active = [first[0]], ["cert"] + [None] * (N - 1), [0.0], 1, False
    torch.cuda.current_stream().synchronize(); T0 = time.perf_counter(); now = lambda: time.perf_counter() - T0
    due = lambda i: S + i * P
    sw = 0; dl = 0; vc = 0.0; dc = 0.0; Vm = 0.0; dm = 0.0; dx = None; over = [0, 0, 0.0]; nd = 0; slen = []; wins = []; x = None; C = st["C"]
    while v < n:
        t, h = now(), len(toks)
        W = st["W"] if "W" in st else window_star(st["F"], st["rej"] / st["seen"], st["m"], st["v0"], st["v1"], hi=48)
        goal = min(n, v + W); cap = min(n, goal + W + 1)
        launch = active or h >= goal
        ww = w if active else max(0, goal - v)
        q = qb(ww + 1)
        guard = due(h) - q - mb * (1 - dl / L) if (h < n and mode == "repair") else 1e9
        j = js[0]
        if launch and j in rd.w and t <= guard:
            if not active:
                active, w, e, t_s = True, ww, v + ww, t
                full = p + toks[:e]; pos = len(p) + v - 1
                x = net.emb[torch.tensor(full[pos:], device="cuda")]
            l = j % L
            x = net.mlp(l, net.attn(l, x, kt, pos), rd.w[j])
            if l == L - 1:
                preds = net.head(x).argmax(-1).tolist()
            torch.cuda.current_stream().synchronize()
            with rd.cv:
                del rd.w[j]
            rd.free.release(); js[0] += 1
            z = now() - t; vc += z; over[0] += z > q; over[2] = max(over[2], z / q)
            if l == L - 1:
                t = now(); active = False; sw += 1; Vm = max(Vm, vc); vc = 0.0; slen.append(round(t - t_s, 3)); wins.append(w)
                C = st["C"] = 0.7 * st["C"] + 0.3 * (t - t_s); st["F"] = 0.8 * st["F"] + 0.2 * sum(rd.times[-L:])
                for i, y in zip(range(v, e + 1), preds):
                    if i >= n: break
                    st["seen"] += 1
                    if i < len(toks) and toks[i] == y:
                        status[i] = "cert" if mode != "repair" or t <= due(i) else "late_ok"
                    elif i < len(toks) and mode == "repair" and due(i) < t:
                        status[i] = "dev"; st["rej"] += 1; rej_at.append(i)
                    else:
                        r = i < len(toks)
                        del toks[i:], ready[i:]
                        toks.append(y); ready.append(t); v = i + 1; dl = 0
                        status[i] = "cert" if mode != "repair" or t <= due(i) else "late_ok"
                        if r:
                            rej_at.append(i); st["rej"] += 1; break
                    if mode != "repair": ready[i] = t
                    v = i + 1
                if CONF and eos in toks[:v]:
                    n = toks.index(eos) + 1
        elif h < n and (dl or h < cap or t >= guard):          # one layer of the draft step
            if dl == 0:
                dc = 0.0; full = p + toks; n0 = 0; c = kd.toks
                while n0 < min(len(c), len(full) - 1) and c[n0] == full[n0]: n0 += 1
                dx, dp, kd.toks = net.emb[torch.tensor(full[n0:], device="cuda")], n0, c[:n0]
            dx = net.mlp(dl, net.attn(dl, dx, kd, dp), net.ffn[bits][dl]); dl += 1
            if dl == L:
                toks.append(int(net.head(dx[-1:]).argmax())); kd.toks = full; dl = 0; nd += 1
                ready.append(now())
            else:
                torch.cuda.current_stream().synchronize()
            z = now() - t; dc += z; b = mb / L + (0.004 if dl == 0 else 0)
            if dl == 0: dm = max(dm, dc)
            over[1] += z > b; over[2] = max(over[2], z / b)
        else:
            with rd.cv:
                if j not in rd.w or not launch:
                    rd.cv.wait(timeout=min(0.05, max(1e-4, guard - t)))
    pb = playback(ready[:n], P, S)
    status = status[:n]
    return {"cert": status.count("cert"), "late_ok": status.count("late_ok"), "dev": status.count("dev"),
            **pb, "n": n, "rej_at": rej_at, "sweeps": sw, "over_layer": over[0], "over_draft": over[1], "over_max": round(over[2], 2),
            "drafts": nd, "V_max": round(Vm, 4), "m_max": round(dm, 4), "slen": slen, "wins": wins, "status": "".join({"cert": "c", "late_ok": "l", "dev": "d"}[s] for s in status[:n])}


def lat(f, k=60):
    ts = []
    for _ in range(k):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return np.array(ts[5:])


ps = [(x["p"], x["set"]) for x in pool if x["role"] == "test"][:KP] if CONF else prompts(tok, "mtbench", 40)
rd = Reader(); rd.start(); js = [0]
seq = (ps[0][0] * 10)[:300]; kv = KV(net, 512); net.extend(seq, kv, 0, bits)


@torch.inference_mode()
def draft_layers():
    x = net.emb[torch.tensor(seq[-2:], device="cuda")]       # two tokens: the longest draft step (after a bonus token)
    for l in range(L):
        x = net.mlp(l, net.attn(l, x, kv, 298), net.ffn[bits][l]); torch.cuda.current_stream().synchronize()
    return net.head(x).argmax().item()


m_s = lat(draft_layers)
one = lambda w: lat(lambda: net.mlp(1, net.attn(1, net.emb[:w].clone(), kv, 300 - w), net.ffn[bits][1]))
q1, q48 = one(1), one(48)
mb = float(m_s.max() * 1.5); qmax = float(max(q1.max(), q48.max()) * 2 + 0.003)
st0 = dict(m=float(np.median(m_s)), v0=float(np.median(q1)) * L, v1=float(max(1e-5, (np.median(q48) - np.median(q1)) / 47)) * L)
while len(rd.times) < 2: time.sleep(.1)


@torch.inference_mode()
def prefill(p):
    """Full-model prompt pass, streamed from disk; not part of the timed stream."""
    k = KV(net, len(p) + 1); x = net.emb[torch.tensor(p, device="cuda")]
    for _ in range(L):
        j = js[0]
        with rd.cv:
            while j not in rd.w: rd.cv.wait()
        x = net.mlp(j % L, net.attn(j % L, x, k, 0), rd.w[j]); torch.cuda.current_stream().synchronize()
        with rd.cv: del rd.w[j]
        rd.free.release(); js[0] += 1
    return int(net.head(x[-1:]).argmax()), k.t


rows, serve_ps = [], [p for p, _ in ps]
first = {}
for i in range(KP): first[i] = prefill(serve_ps[i])
F0 = sum(rd.times[-L:]); S = float(np.ceil(3 * F0 / P)) * P
print(f"disk {np.mean(rd.io)/np.mean(rd.times):.2f} of read time; draft {st0['m']*1e3:.1f} ms (bound {mb*1e3:.1f}), layer job {np.median(q1)*1e3:.2f} ms (bound {qmax*1e3:.1f}), sweep read {F0:.2f} s "
      f"= {sum(net.ffn_bytes)/F0/1e9:.2f} GB/s, S {S:.1f}s", flush=True)
cert = None
if "--certify" in sys.argv:
    from anytimestream.analysis import certify, rejection_curve
    d = json.load(open(sys.argv[sys.argv.index("--certify") + 1]))
    alpha = rejection_curve([[c == "1" for c in r[str(bits)]] for r in d["traces"]
                             if r["temp"] is None and not (r["set"] == "mtbench" and r["i"] < KP)], N - 1)
    while len(rd.times) < 12 * L: prefill(serve_ps[0])
    sw = [sum(rd.times[a:a + L]) for a in range(L, len(rd.times) - L, L)]
    F = 1.1 * max(sw); J = F                                       # read curve: worst sweep seen, plus one sweep of bursts
    m_b, V_b = 1.25 * float(m_s.max()), 2.0 * L * float(np.median(q48))
    ok, W, need = certify(alpha, P, 1e9, F, J, m_b, V_b, 0.0, range(1, 49), L)
    cert = dict(ok=bool(ok and np.isfinite(need) and need < 60), W=W, S=need, F=F, J=J, m=m_b, V=V_b, alpha_end=int(alpha[-1]))
    print("certify", {k: round(v, 4) if isinstance(v, float) else v for k, v in cert.items()}, flush=True)
    S = need
if CONF:
    from anytimestream.analysis import conformal_startup, rejection_curve, startup, trace_startup
    while len(rd.times) < 21 * L: prefill(serve_ps[0])
    sw = [sum(rd.times[a:a + L]) for a in range(L, len(rd.times) - L, L)]
    F = 1.1 * max(sw); J = F
    m_b, V_b = 1.25 * float(m_s.max()), 2.0 * L * float(np.median(q48))
    bad = lambda role: [[c == "1" for c in x["bad"]] for x in pool if x["role"] in role]
    fit = [W for W in range(1, 31) if V_b / L + m_b <= W * P]
    need = lambda traces, W: [trace_startup(t, W, F, J, P, m_b, V_b, 0.0) for t in traces]
    W = min(fit, key=lambda W: np.quantile(need(bad(("tune",)), W), 1 - CONF))
    S = conformal_startup(need(bad(("cal",)), W), CONF)
    known = bad(("tune", "cal")); alpha = rejection_curve(known, N - 1)
    cert = dict(W=W, S=S, F=F, J=J, m=m_b, V=V_b, miss=CONF, S_curve=min(startup(alpha, w, F, J, P, m_b, V_b, 0.0) for w in fit),
                S_replay=min(max(need(known, w)) for w in fit), warm=[round(a, 3) for a in sw], pool=[{k: x[k] for k in ("set", "i", "n", "bad", "role")} for x in pool])
    print("conformal", {k: round(v, 3) if isinstance(v, float) else v for k, v in cert.items() if k not in ("pool", "warm")}, flush=True)
for cond in (("quiet",) if cert else ("quiet", "interference")):
    for mode in (("repair",) if cert else ("repair", "hold")):
        h = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "hog.py"), path]) if cond == "interference" else None   # same random sequence for each mode
        st = dict(st0, F=F0, C=F0, rej=2.0, seen=20.0, **({"W": W} if cert else {}))
        n0 = len(rd.times)
        for i in range(KP):
            r = serve(rd, js, serve_ps[i], first[i], mode, S, mb, lambda w: qmax, st)
            r.update(cond=cond, mode=mode, i=i); rows.append(r)
            if CONF:
                print("served", i, r["n"], r["cert"] == r["n"], r["dev"], r["late"], flush=True)
                save(out + ".part", {"certify": cert, "rows": rows})
        ts = rd.times[n0:]
        sw = [sum(ts[a:a + L]) for a in range(0, len(ts) - L, L)]
        print(cond, mode, {k: round(float(np.mean([r[k] for r in rows if r["cond"] == cond and r["mode"] == mode])), 4)
              for k in ("cert", "late_ok", "dev", "late", "pause", "longest", "sweeps", "drafts", "over_layer", "over_draft", "over_max", "V_max", "m_max")}, "sweep read s med/max", round(np.median(sw), 2), round(max(sw), 2), flush=True)
        if h: h.kill(); h.wait()
        rows.append({"cond": cond, "mode": mode, "sweep_read": [round(a, 3) for a in sw]})
save(out, {"model": name, "bits": bits, "P": P, "S": S, "N": N, "F0": F0, "st": st0, "mb": mb, "qmax": qmax, "certify": cert, "rows": rows})
os.remove(path); os._exit(0)
