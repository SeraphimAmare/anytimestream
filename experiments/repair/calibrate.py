"""Where does the RAM draft disagree with the full model, on the full model's own text? (rejection curves)
Also times a draft step and the compute of a verification window. usage: calibrate.py MODEL OUT [N] [--sample]"""
from common import *
from qwen import rtn
name, out = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 256
BITS = (2, 3, 4)
tok, net = load(name, ())                    # low-bit copies are made one precision at a time, to fit 16 GB
eos = tok.eos_token_id
res = {"model": name, "ffn_bytes": sum(net.ffn_bytes), "layers": net.L, "traces": [], "timing": {}}


def timeit(f, k=20):
    ts = []
    for _ in range(k + 3):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    ts = sorted(ts[3:])
    return ts[k // 2]


runs = []
for kind in ("gsm8k", "mtbench"):
    for pi, (p, _) in enumerate(prompts(tok, kind, int(os.environ.get("PROMPTS", 50)))):
        for temp in ((None, 0.7) if "--sample" in sys.argv else (None,)):
            noise = None
            if temp:
                g = torch.Generator("cuda").manual_seed(pi)
                noise = -torch.log(-torch.log(torch.rand(N, net.emb.shape[0], generator=g, device="cuda").clamp(1e-9, 1 - 1e-7)))
            y = generate(net, p, N, eos, noise=noise, temp=temp)
            res["traces"].append({"set": kind, "i": pi, "temp": temp, "n": len(y)}); runs.append((p, y, pi, temp))
        if pi % 10 == 0:
            print(kind, pi, flush=True)
for b in BITS + ("full",):
    if b != "full":
        net.ffn[b] = [[rtn(w, b) for w in f] for f in net.ffn["full"]]
    for row, (p, y, pi, temp) in zip(res["traces"], runs):
        lg = net.extend(p + y[:-1], KV(net, len(p) + N), 0, b)[len(p) - 1:].float()
        if temp:
            g = torch.Generator("cuda").manual_seed(pi)
            noise = -torch.log(-torch.log(torch.rand(N, net.emb.shape[0], generator=g, device="cuda").clamp(1e-9, 1 - 1e-7)))
            lg = lg / temp + noise[:len(y)]
        row[str(b)] = "".join(str(int(a != c)) for a, c in zip(lg.argmax(-1).tolist(), y))
    print(b, round(sum(r[str(b)].count("1") for r in res["traces"]) / sum(r["n"] for r in res["traces"]), 4), flush=True)
    if b != "full" and b != BITS[-1]:
        del net.ffn[b]; torch.cuda.empty_cache()
p = prompts(tok, "mtbench", 1)[0][0]
seq = (p * 10)[:300]
kv = KV(net, 512); net.extend(seq, kv, 0)
res["timing"]["draft"] = timeit(lambda: net.extend(seq, kv, 299, 4, last_only=True).argmax().item())
for w in (1, 2, 4, 8, 16, 32, 64):
    res["timing"][f"verify{w}"] = timeit(lambda: net.extend(seq, kv, 300 - w).argmax(-1).tolist())
print(res["timing"])
save(out, res)
