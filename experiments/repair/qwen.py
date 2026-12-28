"""Minimal Qwen2 inference with explicit KV caches, a compressed FFN copy, and per-token FFN upgrades.

Attention, norms and embeddings stay in RAM at full precision (as in LeanStream); FFNs have a
low-bit copy in RAM ("draft") and full weights that would live on flash ("full").
"""
import torch
import torch.nn.functional as F


def rtn(w, bits, group=32):
    """Group-wise asymmetric round-to-nearest fake quantisation along the input dimension."""
    if bits >= 16:
        return w.clone()
    o, i = w.shape
    pad = (-i) % group
    x = F.pad(w.float(), (0, pad)).view(o, -1, group)
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    lo, hi = lo.clamp(max=0), hi.clamp(min=0)
    s = ((hi - lo) / (2 ** bits - 1)).clamp(min=1e-8)
    z = torch.round(-lo / s)
    q = (torch.round(x / s) + z).clamp(0, 2 ** bits - 1)
    return ((q - z) * s).view(o, -1)[:, :i].to(w.dtype)


class KV:
    def __init__(self, net, maxlen):
        shape = (net.L, 2, net.kvh, maxlen, net.hd)
        self.t = torch.zeros(shape, dtype=net.dtype, device=net.dev)
        self.toks = []


class Qwen:
    def __init__(self, hf_model, bits=(), device="cuda", dtype=torch.float16):
        c = hf_model.config
        sd = hf_model.state_dict()
        self.dev, self.dtype = device, dtype
        g = lambda k: sd[k].to(device=device, dtype=dtype)
        self.L, self.d = c.num_hidden_layers, c.hidden_size
        self.h, self.kvh = c.num_attention_heads, c.num_key_value_heads
        self.hd = self.d // self.h
        self.eps = c.rms_norm_eps
        theta = getattr(c, "rope_theta", None) or c.rope_parameters["rope_theta"]
        self.emb = g("model.embed_tokens.weight")
        self.lm = self.emb if c.tie_word_embeddings else g("lm_head.weight")
        self.norm = g("model.norm.weight")
        self.layers, self.ffn = [], {"full": []}
        for b in bits:
            self.ffn[b] = []
        for l in range(self.L):
            p = f"model.layers.{l}."
            self.layers.append({k: g(p + n) for k, n in dict(
                n1="input_layernorm.weight", n2="post_attention_layernorm.weight",
                q="self_attn.q_proj.weight", qb="self_attn.q_proj.bias", k="self_attn.k_proj.weight",
                kb="self_attn.k_proj.bias", v="self_attn.v_proj.weight", vb="self_attn.v_proj.bias",
                o="self_attn.o_proj.weight").items()})
            full = [g(p + f"mlp.{n}_proj.weight") for n in ("gate", "up", "down")]
            self.ffn["full"].append(full)
            for b in bits:
                self.ffn[b].append([rtn(w, b) for w in full])
        self.ffn_bytes = [sum(w.numel() * w.element_size() for w in f) for f in self.ffn["full"]]
        self.down_norm = [f[2].float().norm(dim=0).to(dtype) for f in self.ffn["full"]]
        inv = 1.0 / theta ** (torch.arange(0, self.hd, 2, device=device).float() / self.hd)
        ang = torch.outer(torch.arange(4096, device=device).float(), inv)
        self.cos, self.sin = ang.cos().to(dtype), ang.sin().to(dtype)

    def rms(self, x, w):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).to(self.dtype) * w

    def rot(self, x, pos, n):
        c, s = self.cos[pos:pos + n], self.sin[pos:pos + n]
        a, b = x.chunk(2, -1)
        return torch.cat([a * c - b * s, b * c + a * s], -1)

    def attn(self, l, x, kv, pos):
        W, n = self.layers[l], x.shape[0]
        y = self.rms(x, W["n1"])
        q = F.linear(y, W["q"], W["qb"]).view(n, self.h, self.hd).transpose(0, 1)
        k = F.linear(y, W["k"], W["kb"]).view(n, self.kvh, self.hd).transpose(0, 1)
        v = F.linear(y, W["v"], W["vb"]).view(n, self.kvh, self.hd).transpose(0, 1)
        kv.t[l, 0, :, pos:pos + n] = self.rot(k, pos, n)
        kv.t[l, 1, :, pos:pos + n] = v
        r = self.h // self.kvh
        K = kv.t[l, 0, :, :pos + n].repeat_interleave(r, 0)
        V = kv.t[l, 1, :, :pos + n].repeat_interleave(r, 0)
        mask = None
        if n > 1:
            mask = torch.ones(n, pos + n, dtype=torch.bool, device=x.device).tril(pos)
        o = F.scaled_dot_product_attention(self.rot(q, pos, n)[None], K[None], V[None], attn_mask=mask)[0]
        return x + F.linear(o.transpose(0, 1).reshape(n, self.d), W["o"])

    def mlp(self, l, x, w):
        y = self.rms(x, self.layers[l]["n2"])
        return x + F.linear(F.silu(F.linear(y, w[0])) * F.linear(y, w[1]), w[2])

    def mlp_mix(self, l, x, low, f):
        """Low-bit FFN with the top fraction f of neurons (by predicted contribution) at full precision."""
        y = self.rms(x, self.layers[l]["n2"])
        q, w = self.ffn[low][l], self.ffn["full"][l]
        aq = F.silu(F.linear(y, q[0])) * F.linear(y, q[1])
        af = F.silu(F.linear(y, w[0])) * F.linear(y, w[1])
        k = max(1, int(f * aq.shape[-1]))
        idx = (aq.abs().float() * self.down_norm[l]).topk(k, -1).indices
        M = torch.zeros_like(aq).scatter_(-1, idx, 1.0)
        return x + F.linear(aq * (1 - M), q[2]) + F.linear(af * M, w[2])

    def head(self, x):
        return F.linear(self.rms(x, self.norm), self.lm)

    @torch.inference_mode()
    def forward(self, toks, kv, which="full", mix=None, last_only=False):
        """Extend kv (reusing its longest common prefix with toks) and return logits of new positions."""
        n0 = 0
        c = kv.toks
        lim = min(len(c), len(toks) - 1)
        while n0 < lim and c[n0] == toks[n0]:
            n0 += 1
        return self.extend(toks, kv, n0, which, mix, last_only)

    @torch.inference_mode()
    def extend(self, toks, kv, pos, which="full", mix=None, last_only=False):
        x = self.emb[torch.tensor(toks[pos:], device=self.dev)]
        for l in range(self.L):
            x = self.attn(l, x, kv, pos)
            x = self.mlp(l, x, self.ffn[which][l]) if mix is None else self.mlp_mix(l, x, which, mix)
        kv.toks = list(toks)
        return self.head(x[-1:] if last_only else x)


class PairOracle:
    """Draft/full-model pair as the scheduler's oracle; memoised, greedy. Prompt handled internally."""

    def __init__(self, net, prompt, bits, maxlen=1024):
        self.net, self.p, self.bits = net, list(prompt), bits
        self.kd, self.kt = KV(net, maxlen), KV(net, maxlen)
        self.md, self.mt = {}, {}

    def _t(self, prefixes_from, toks, e):
        """Full-model greedy choice at positions prefixes_from..e of the response."""
        out, miss = [], None
        keys = [tuple(toks[:i]) for i in range(prefixes_from, e + 1)]
        for i, k in zip(range(prefixes_from, e + 1), keys):
            if k not in self.mt:
                miss = i
                break
        if miss is not None:
            full = self.p + list(toks[:e])
            need = len(self.p) + miss                      # tokens needed to predict position `miss`
            n0, c = 0, self.kt.toks
            lim = min(len(c), need - 1)
            while n0 < lim and c[n0] == full[n0]:
                n0 += 1
            lg = self.net.extend(full, self.kt, n0, "full")
            pred = lg[need - 1 - n0:].argmax(-1).tolist()
            for k, y in zip(keys[miss - prefixes_from:], pred):
                self.mt.setdefault(k, y)
        return [self.mt[k] for k in keys]

    def first(self):
        return self._t(0, [], 0)[0]

    def draft(self, toks):
        k = tuple(toks)
        if k not in self.md:
            lg = self.net.forward(self.p + list(toks), self.kd, self.bits, last_only=True)
            self.md[k] = int(lg[-1].argmax())
        return self.md[k]

    def target(self, toks, v, e):
        return self._t(v, toks, e)
