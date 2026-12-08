"""Audio-only pretraining model on Mimi codes (8 books, 12.5 Hz).

Temporal: a looped transformer over frames. Prelude layers, then a core block run `loops` times with the prelude
output injected at every loop (adapter over [state, prelude]), then coda layers. Input of a frame is the sum of its
book embeddings; book 0 is predicted from the temporal output by a linear head.
Depth: a small transformer over the books of the next frame predicts books 1..7 from the temporal state and the
books before them (teacher forcing in training, sampled one by one in generation).
Acoustic delay 1 (Moshi): in the model's sequence D, D[t, 0] = x[t, 0] and D[t, k] = x[t - 1, k] for k >= 1.

Token ids per book: 0..2047 Mimi codes, GAP = 2048 (a jump in time between two clips of one episode, also predicted),
BOS = 2049 (input only: position 0 of the delayed books and padding).
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

CARD = 2048
GAP = 2048
BOS = 2049
NIN = 2050  # input vocabulary per book
NOUT = 2049  # predicted classes per book: codes + GAP


@dataclass
class Cfg:
    books: int = 8
    d: int = 2048
    heads: int = 16
    kv: int = 4
    ff: int = 5632
    prelude: int = 2
    core: int = 4
    loops: int = 4
    coda: int = 2
    dd: int = 1024
    dheads: int = 16
    dff: int = 2816
    dlayers: int = 6
    max_len: int = 4096
    rope_base: float = 10000.0
    w_acoustic: float = 0.15
    z_loss: float = 1e-4

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def rope_tables(hd: int, n: int, base: float):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    f = torch.outer(torch.arange(n, dtype=torch.float32), inv)
    return f.cos(), f.sin()  # [n, hd/2]


def rope(x, cos, sin):  # x [B, T, H, D]; cos/sin [T, D/2]
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    c, s = cos[None, :, None, :].to(x.dtype), sin[None, :, None, :].to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


class Attn(nn.Module):
    def __init__(self, d: int, h: int, kv: int):
        super().__init__()
        self.h, self.kv, self.hd = h, kv, d // h
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv * self.hd, bias=False)
        self.v = nn.Linear(d, kv * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.qn, self.kn = RMSNorm(self.hd), RMSNorm(self.hd)

    def forward(self, x, cos=None, sin=None, cache=None, mask=None):
        """cache (generation): a list, [] before the prefill, then [k, v] of the positions seen so far; a call
        with a filled cache takes one new position. mask: bool [B, 1, t, keys] (True = may attend) in place of the
        causal rule (generation with rows of different start, left-padded)."""
        b, t, _ = x.shape
        q = self.qn(self.q(x).view(b, t, self.h, self.hd))
        k = self.kn(self.k(x).view(b, t, self.kv, self.hd))
        v = self.v(x).view(b, t, self.kv, self.hd)
        if cos is not None:
            q, k = rope(q, cos, sin), rope(k, cos, sin)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        causal = True
        if cache is not None:
            if cache:
                if t != 1:
                    raise ValueError("a filled cache takes one position per call")
                k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
                causal = False  # one query, the last position: it sees every key
            cache[:] = [k, v]
        if self.kv != self.h:
            k = k.repeat_interleave(self.h // self.kv, dim=1)
            v = v.repeat_interleave(self.h // self.kv, dim=1)
        if mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.o(y.transpose(1, 2).reshape(b, t, -1))


class Block(nn.Module):
    def __init__(self, d: int, h: int, kv: int, ff: int):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = Attn(d, h, kv)
        self.w1 = nn.Linear(d, ff, bias=False)
        self.w3 = nn.Linear(d, ff, bias=False)
        self.w2 = nn.Linear(ff, d, bias=False)

    def forward(self, x, cos=None, sin=None, cache=None, mask=None):
        x = x + self.attn(self.n1(x), cos, sin, cache, mask)
        y = self.n2(x)
        return x + self.w2(F.silu(self.w1(y)) * self.w3(y))


class Temporal(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.emb = nn.ModuleList([nn.Embedding(NIN, c.d) for _ in range(c.books)])
        mk = lambda n: nn.ModuleList([Block(c.d, c.heads, c.kv, c.ff) for _ in range(n)])  # noqa: E731
        self.prelude, self.core, self.coda = mk(c.prelude), mk(c.core), mk(c.coda)
        self.ns = RMSNorm(c.d)
        self.adapter = nn.Linear(2 * c.d, c.d, bias=False)
        self.out = RMSNorm(c.d)
        cos, sin = rope_tables(c.d // c.heads, c.max_len, c.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, inp):  # inp [B, T, K] ids < NIN
        t = inp.shape[1]
        cos, sin = self.cos[:t], self.sin[:t]
        e = self.emb[0](inp[..., 0])
        for k in range(1, self.c.books):
            e = e + self.emb[k](inp[..., k])
        for b in self.prelude:
            e = b(e, cos, sin)
        s = e
        for _ in range(self.c.loops):
            s = self.adapter(torch.cat([self.ns(s), e], -1))
            for b in self.core:
                s = b(s, cos, sin)
        for b in self.coda:
            s = b(s, cos, sin)
        return self.out(s)


class Depth(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        n = c.books - 1
        self.proj = nn.Linear(c.d, c.dd, bias=False)
        self.emb = nn.ModuleList([nn.Embedding(NIN, c.dd) for _ in range(n)])
        self.pos = nn.Parameter(torch.zeros(n, c.dd))
        self.blocks = nn.ModuleList([Block(c.dd, c.dheads, c.dheads, c.dff) for _ in range(c.dlayers)])
        self.norm = RMSNorm(c.dd)
        self.heads = nn.ModuleList([nn.Linear(c.dd, NOUT, bias=False) for _ in range(n)])

    def forward(self, h, prev):  # h [N, d]; prev [N, K-1]: D[t+1, 0..K-2] -> logits for D[t+1, 1..K-1]
        x = torch.stack([self.emb[j](prev[:, j]) for j in range(prev.shape[1])], 1)
        x = x + self.proj(h)[:, None] + self.pos[None].to(x.dtype)
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        return torch.stack([self.heads[j](x[:, j]) for j in range(len(self.heads))], 1)


def delay(x):
    """x [B, T, K] raw codes (-1 = pad) -> D with books 1.. shifted one frame later, BOS at t = 0."""
    d = torch.empty_like(x)
    d[:, :, 0] = x[:, :, 0]
    d[:, 1:, 1:] = x[:, :-1, 1:]
    d[:, 0, 1:] = BOS
    return d


class PT(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.temporal = Temporal(c)
        self.head0 = nn.Linear(c.d, NOUT, bias=False)
        self.depth = Depth(c)
        self.apply(self._init)
        for name, p in self.named_parameters():  # residual outputs scaled by depth
            if name.endswith("attn.o.weight") or name.endswith("w2.weight"):
                n_eff = c.dlayers if name.startswith("depth") else c.prelude + c.core * c.loops + c.coda
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_eff))
        nn.init.normal_(self.depth.pos, std=0.02)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        """x [B, T+1, K] int64 raw codes, -1 = pad. Returns the loss and its parts."""
        c = self.c
        dd = delay(x)
        inp = torch.where(dd[:, :-1] < 0, BOS, dd[:, :-1])
        nxt = dd[:, 1:]  # D[t+1]: targets
        b, t, k = nxt.shape
        h = self.temporal(inp)
        l0 = self.head0(h).float().reshape(b * t, NOUT)
        t0 = nxt[..., 0].reshape(-1)
        v0 = (t0 >= 0).float()  # weights, not boolean indexing: static shapes for torch.compile
        n0 = v0.sum().clamp_min(1)
        ce0 = (F.cross_entropy(l0, t0.clamp_min(0), reduction="none") * v0).sum() / n0
        lse0 = torch.logsumexp(l0, -1)
        acc0 = ((l0.argmax(-1) == t0).float() * v0).sum() / n0
        nf = nxt.reshape(b * t, k)
        prev = torch.where(nf[:, : k - 1] < 0, BOS, nf[:, : k - 1])
        la = self.depth(h.reshape(b * t, -1), prev).float()  # [N, K-1, NOUT]
        ta = nf[:, 1:]
        va = (ta >= 0).float()
        cea = F.cross_entropy(la.reshape(-1, NOUT), ta.clamp_min(0).reshape(-1), reduction="none").view_as(ta)
        per_book = (cea * va).sum(0) / va.sum(0).clamp_min(1)
        lsea = torch.logsumexp(la, -1)
        z = (lse0 ** 2 * v0).sum() / n0 + (lsea ** 2 * va).sum() / va.sum().clamp_min(1)
        loss = ce0 + c.w_acoustic * per_book.sum() + c.z_loss * z
        return {"loss": loss, "ce0": ce0.detach(), "ce_ac": per_book.mean().detach(), "acc0": acc0.detach(),
                "per_book": per_book.detach()}

    @torch.no_grad()
    def generate(self, prompt, n: int, temp: float = 0.8, topk: int = 250):
        """prompt [B, P, K] raw codes (no pad) -> [B, P + n - 1, K] raw codes, the prompt then the continuation."""
        b, p, k = prompt.shape
        dev = prompt.device
        full = torch.full((b, p + n, k), -1, dtype=torch.long, device=dev)
        full[:, :p] = prompt
        dd = delay(full)  # D[p, 1:] = x[p-1, 1:] is known; everything after is sampled
        known = dd >= 0
        known[:, p:, 0] = False
        known[:, p + 1 :, 1:] = False

        def draw(logits):
            logits = logits.float() / max(temp, 1e-5)
            if topk:
                v, _ = logits.topk(topk, -1)
                logits = logits.masked_fill(logits < v[..., -1:], -float("inf"))
            return torch.multinomial(logits.softmax(-1), 1)[:, 0]

        for t in range(p, p + n):
            inp = torch.where(dd[:, :t] < 0, BOS, dd[:, :t])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                h = self.temporal(inp)[:, -1]
                if not known[0, t, 0]:
                    dd[:, t, 0] = draw(self.head0(h))
                for j in range(k - 1):
                    if known[0, t, j + 1]:
                        continue
                    prev = torch.where(dd[:, t, : k - 1] < 0, BOS, dd[:, t, : k - 1])
                    dd[:, t, j + 1] = draw(self.depth(h, prev)[:, j])
        x = torch.empty((b, p + n - 1, k), dtype=torch.long, device=dev)
        x[:, :, 0] = dd[:, : p + n - 1, 0]
        x[:, :, 1:] = dd[:, 1 : p + n, 1:]
        return x
