"""Where does the RAM draft disagree with the full model, on the full model's own text? (rejection curves)
Also times a draft step and the compute of a verification window. usage: calibrate.py MODEL OUT [N] [--sample]"""
from common import *
name, out = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 256
BITS = (2, 3, 4)
tok, net = load(name, BITS)
eos = tok.eos_token_id
res = {"model": name, "ffn_bytes": sum(net.ffn_bytes), "layers": net.L, "traces": [], "timing": {}}


def timeit(f, k=20):
    ts = []
    for _ in range(k + 3):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    ts = sorted(ts[3:])
    return ts[k // 2]


for kind in ("gsm8k", "mtbench"):
    for pi, (p, _) in enumerate(prompts(tok, kind, int(os.environ.get("PROMPTS", 50)))):
        for temp in ((None, 0.7) if "--sample" in sys.argv else (None,)):
            noise = None
            if temp:
                g = torch.Generator("cuda").manual_seed(pi)
                noise = -torch.log(-torch.log(torch.rand(N, net.emb.shape[0], generator=g, device="cuda").clamp(1e-9, 1 - 1e-7)))
            y = generate(net, p, N, eos, noise=noise, temp=temp)
            row = {"set": kind, "i": pi, "temp": temp, "n": len(y)}
            for b in BITS + ("full",):
                lg = net.extend(p + y[:-1], KV(net, len(p) + N), 0, b)[len(p) - 1:].float()
                pr = (lg / temp + noise[:len(y)]).argmax(-1) if temp else lg.argmax(-1)
                row[str(b)] = "".join(str(int(a != c)) for a, c in zip(pr.tolist(), y))
            res["traces"].append(row)
        if pi % 10 == 0:
            print(kind, pi, {str(b): round(sum(r[str(b)].count("1") for r in res["traces"]) / sum(r["n"] for r in res["traces"]), 4)
                             for b in BITS + ("full",)}, flush=True)
p = prompts(tok, "mtbench", 1)[0][0]
seq = (p * 10)[:300]
kv = KV(net, 512); net.extend(seq, kv, 0)
res["timing"]["draft"] = timeit(lambda: net.extend(seq, kv, 299, 3, last_only=True).argmax().item())
for w in (1, 2, 4, 8, 16, 32, 64):
    res["timing"][f"verify{w}"] = timeit(lambda: net.extend(seq, kv, 300 - w).argmax(-1).tolist())
print(res["timing"])
save(out, res)
