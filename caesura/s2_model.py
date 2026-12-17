"""Stage-2 model: the pretrained audio LM (looped temporal transformer + depth transformer, Mimi 8 books) conditioned by
one sequence  [SEP ctx][context turn][SEP prm][voice prompt][SEP txt][text tokens][SEP tgt][target turn + END].

Audio pieces are delayed one by one as in pretraining (D[i, 0] = x[i, 0], D[i, k] = x[i - 1, k], BOS at row 0, and
row n holds END = GAP in book 0 plus the last frame's books 1..). Text positions take a text-token embedding, SEP
positions a learned vector per piece type, and every position adds a zero-initialised piece-type embedding, so at
step 0 the audio positions see exactly what the pretrained model saw. Loss only on the target piece (book 0 from the temporal
state, books 1.. from the depth transformer), weights as in pretraining.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pt_model import BOS, GAP, NOUT, PT, Cfg

T_CTX, T_PRM, T_TXT, T_TGT, T_PAD = 0, 1, 2, 3, 4


class PhonEnc(nn.Module):
    """The phonemes of a text token's word [N, P] (0 = pad) -> a vector added to the token's embedding. The output
    layer starts at zero, so a model with it starts exactly as the model without it (recipe s2-v2 -> s2-v3)."""

    def __init__(self, n_sym: int, p: int, d_out: int, dm: int = 256, layers: int = 2, heads: int = 4):
        super().__init__()
        self.emb = nn.Embedding(n_sym, dm, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(p, dm) * 0.02)
        layer = nn.TransformerEncoderLayer(dm, heads, 4 * dm, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dm)
        self.out = nn.Linear(dm, d_out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, ph):
        m = ph > 0
        pad = ~m
        pad[:, 0] = False  # a token without a word: one (pad) key, no all-masked row (NaN)
        x = self.emb(ph) + self.pos[: ph.shape[1]]
        x = self.enc(x, src_key_padding_mask=pad)
        x = self.norm(x)
        x = (x * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1)
        return self.out(x)


class S2(nn.Module):
    def __init__(self, c: Cfg, vocab: int, phon: int = 0, levels: int = 0, multi: bool = False):
        """phon: phonemes per word (0: BPE text only, recipe s2-v2). levels: manner levels (0: none); the level rides
        on the SEP tgt position as sep = 2 + level (sep 1: a separator without a level), its vector starts at zero."""
        super().__init__()
        self.c = c
        self.pt = PT(c)
        self.text = nn.Embedding(vocab, c.d)
        self.sep = nn.Embedding(4, c.d)
        self.typ = nn.Embedding(5, c.d)
        nn.init.normal_(self.text.weight, std=0.02)
        nn.init.normal_(self.sep.weight, std=0.02)
        nn.init.zeros_(self.typ.weight)
        self.n_phon = phon
        if phon:
            from .phon import N_SYM, N_SYM_MULTI

            self.phon = PhonEnc(N_SYM_MULTI if multi else N_SYM, phon, c.d)
        self.n_lvl = levels
        if levels:
            self.lvl = nn.Embedding(levels, c.d)
            nn.init.zeros_(self.lvl.weight)

    def new_params(self):
        return ([self.text.weight, self.sep.weight, self.typ.weight] + (list(self.phon.parameters()) if self.n_phon else [])
                + ([self.lvl.weight] if self.n_lvl else []))

    def hidden(self, inp, txt, typ, sep, cache=None, pos: int = 0, mask=None):
        """inp [B, L, K] ids < NIN (BOS off audio); txt [B, L] (-1 off text) or [B, L, 1 + P] (column 0 the BPE id,
        columns 1.. the word's phonemes, 0 off text); typ [B, L]; sep [B, L] bool.
        cache (generation): a list of per-layer-pass key/value slots ([] before the prefill); pos: the position of
        inp's first row (the number of positions already in the cache). mask: bool [B, 1, t, keys] for every
        attention (see Attn), None: causal."""
        T = self.pt.temporal
        ph = None
        if txt.dim() == 3:
            ph, txt = txt[..., 1:], txt[..., 0]
        e = T.emb[0](inp[..., 0])
        for k in range(1, self.c.books):
            e = e + T.emb[k](inp[..., k])
        is_txt = (txt >= 0)[..., None]
        te = self.text(txt.clamp_min(0))
        if self.n_phon:
            if ph is None:
                raise ValueError("this model reads phonemes: txt must be [B, L, 1 + P]")
            b_, l_, p_ = ph.shape
            te = te + self.phon(ph.reshape(b_ * l_, p_)).view(b_, l_, -1).to(te.dtype)
        e = torch.where(is_txt, te.to(e.dtype), e)
        sb = sep if sep.dtype == torch.bool else sep > 0
        e = torch.where(sb[..., None], self.sep(typ.clamp_max(3)).to(e.dtype), e)
        if self.n_lvl and sep.dtype != torch.bool:
            lv = sep.long() - 2  # >= 0 only at a SEP tgt that carries a level
            e = e + torch.where((lv >= 0)[..., None], self.lvl(lv.clamp(0, self.n_lvl - 1)).to(e.dtype),
                                torch.zeros_like(e))
        e = e + self.typ(typ).to(e.dtype)
        t = e.shape[1]
        cos, sin = T.cos[pos : pos + t], T.sin[pos : pos + t]
        slot = iter(range(10 ** 6))

        def kv():  # one key/value slot per layer pass (the core's blocks run once per loop: a slot per loop)
            if cache is None:
                return None
            i = next(slot)
            while len(cache) <= i:
                cache.append([])
            return cache[i]

        for b in T.prelude:
            e = b(e, cos, sin, kv(), mask)
        s = e
        for _ in range(self.c.loops):
            s = T.adapter(torch.cat([T.ns(s), e], -1))
            for b in T.core:
                s = b(s, cos, sin, kv(), mask)
        for b in T.coda:
            s = b(s, cos, sin, kv(), mask)
        return T.out(s)

    def forward(self, inp, txt, typ, sep, nxt):
        """nxt [B, L, K]: the row predicted AT each position (-1 = no loss). Returns the loss and its parts."""
        c = self.c
        b, t, k = nxt.shape
        h = self.hidden(inp, txt, typ, sep)
        l0 = self.pt.head0(h).float().reshape(b * t, NOUT)
        t0 = nxt[..., 0].reshape(-1)
        v0 = (t0 >= 0).float()
        n0 = v0.sum().clamp_min(1)
        ce0 = (F.cross_entropy(l0, t0.clamp_min(0), reduction="none") * v0).sum() / n0
        lse0 = torch.logsumexp(l0, -1)
        acc0 = ((l0.argmax(-1) == t0).float() * v0).sum() / n0
        nf = nxt.reshape(b * t, k)
        prev = torch.where(nf[:, : k - 1] < 0, BOS, nf[:, : k - 1])
        la = self.pt.depth(h.reshape(b * t, -1), prev).float()
        ta = nf[:, 1:]
        va = (ta >= 0).float()
        cea = F.cross_entropy(la.reshape(-1, NOUT), ta.clamp_min(0).reshape(-1), reduction="none").view_as(ta)
        per_book = (cea * va).sum(0) / va.sum(0).clamp_min(1)
        lsea = torch.logsumexp(la, -1)
        z = (lse0 ** 2 * v0).sum() / n0 + (lsea ** 2 * va).sum() / va.sum().clamp_min(1)
        loss = ce0 + c.w_acoustic * per_book.sum() + c.z_loss * z
        return {"loss": loss, "ce0": ce0.detach(), "ce_ac": per_book.mean().detach(), "acc0": acc0.detach(),
                "n0": n0.detach()}

    @torch.no_grad()
    def generate(self, inp, txt, typ, sep, max_frames: int, temp: float = 0.8, topk: int = 250, tgt=None):
        """One take: generate_n(..., n=1)[0]."""
        return self.generate_n(inp, txt, typ, sep, max_frames, temp, topk, tgt, n=1)[0]

    @torch.no_grad()
    def generate_n(self, inp, txt, typ, sep, max_frames: int, temp: float = 0.8, topk: int = 250, tgt=None,
                   n: int = 1, use_cache: bool = True, sil=None, lvl_guide: float = 1.0,
                   alt=None, alt_guide: float = 1.0, depth_temp: float | None = None, depth_topk: int | None = None,
                   end_hold: int = 0, fuse: bool = True, on_row=None):
        """One prefix (batch 1) ending with the SEP tgt position -> n takes sampled side by side (one batch), each
        raw target codes [f, K] (f <= max_frames new frames). tgt: raw codes [m, K] of the target's start, already
        spoken (continuation: the text covers them and what follows); they are fed in delayed form and returned in
        front of the new frames, except that the books 1.. of their last frame are drawn again (that row also
        carries the first new book-0 code). use_cache: the prefix runs once and every step feeds only its new row
        (key/value cache); False recomputes the whole sequence each step (the reference).
        sil: (codes, max_run) limits pauses: book-0 codes that decode to silence (a LongTensor, from data) and the
        longest run of them allowed in a row; once a take has max_run silent frames in a row, those codes are masked
        for its next frame (speech or END must follow). None: no limit.
        lvl_guide: guidance on the manner level (a prefix whose SEP tgt carries one, models trained with level
        dropout): each step also runs the same takes without the level (SEP tgt sep = 1) in the same batch and draws
        from uncond + lvl_guide * (cond - uncond), book 0 and the depth books alike. 1: the plain conditional.
        alt: (inp, txt, typ, sep) of another prefix (batch 1, e.g. the same text without the voice prompt, which
        prompt dropout trained) with alt_guide: a second stream with its own cache sees the same new rows, and the
        draw is from alt + alt_guide * (this - alt). Both together (the alt prefix carries the same level): draw from
        c + (lvl_guide - 1) * (c - uncond) + (alt_guide - 1) * (c - alt), c the conditional.
        depth_temp / depth_topk: sampling of books 1.. (the acoustic detail) apart from book 0; None: temp / topk.
        A cooler draw there removes most sudden high, metallic syllables (CS-62).
        end_hold: each take refuses END the first end_hold times it draws it (draws again without END), so a last
        word is finished before the take stops (CS-62: last word spoken 87% -> 99%).
        fuse: run the alt stream in the main batch (one temporal pass per frame); False: its own pass (reference).
        on_row: called with each drawn row [n, K] (delayed form: book 0 of frame r, books 1.. of frame r - 1)."""
        k = self.c.books
        dev = inp.device
        rows = []

        def tgt_rows(m):  # m target rows: no text, no phonemes, piece type tgt
            if txt.dim() == 3:
                nt = torch.zeros((1, m, txt.shape[2]), dtype=txt.dtype, device=dev)
                nt[..., 0] = -1
            else:
                nt = torch.full((1, m), -1, dtype=txt.dtype, device=dev)
            return (nt, torch.full((1, m), T_TGT, dtype=typ.dtype, device=dev),
                    torch.zeros((1, m), dtype=sep.dtype, device=dev))

        two = alt is not None and alt_guide != 1.0
        if two:
            alt = tuple(alt)
            if alt[3].dtype != sep.dtype:
                alt = alt[:3] + (alt[3].to(sep.dtype),)
        if tgt is not None and len(tgt):
            m = len(tgt)
            d = torch.full((m, k), BOS, dtype=torch.long, device=dev)
            d[:, 0] = tgt[:, 0]
            d[1:, 1:] = tgt[:-1, 1:]
            nt, ty, se = tgt_rows(m)
            inp, txt, typ, sep = (torch.cat([inp, d[None]], 1), torch.cat([txt, nt], 1), torch.cat([typ, ty], 1),
                                  torch.cat([sep, se], 1))
            if two:
                alt = tuple(torch.cat([a_, b_], 1) for a_, b_ in zip(alt, (d[None], nt, ty, se)))
            rows = [r_.expand(n, k) for r_ in d]
        r0 = len(rows)
        rep = lambda z: z.expand(n, *z.shape[1:]).contiguous()  # noqa: E731
        inp, txt, typ, sep = rep(inp), rep(txt), rep(typ), rep(sep)
        nt1, ty1, se1 = (rep(z) for z in tgt_rows(1))
        a1 = (nt1, ty1, se1)  # the alt stream's new-row pieces: n rows, never doubled by the level guidance
        if two:
            alt = tuple(rep(z) for z in alt)
        guide = lvl_guide != 1.0 and sep.dtype != torch.bool and bool((sep >= 2).any())
        if guide:  # takes 0..n-1 with the level, n..2n-1 the same takes without it
            sep_u = sep.clone()
            sep_u[sep_u >= 2] = 1
            inp, txt, typ = (torch.cat([z, z]) for z in (inp, txt, typ))
            sep = torch.cat([sep, sep_u])
            nt1, ty1, se1 = (torch.cat([z, z]) for z in (nt1, ty1, se1))
        nb = inp.shape[0]  # rows of the main stream: n, or 2n with the level guidance
        # Both streams in one batch (one temporal pass per frame): the alt prefix, shorter by the text rows, is
        # left-padded to the main one's length and its pad keys masked. RoPE sees only position differences, so the
        # shift by the pad changes nothing; a pad query sees itself only (no empty softmax row).
        fuse = fuse and two and use_cache and inp.shape[1] >= alt[0].shape[1]
        mask = valid = None
        if fuse:
            p_ = inp.shape[1] - alt[0].shape[1]
            padl = lambda z: torch.cat([z[:, :1].expand(-1, p_, *z.shape[2:]), z], 1)  # noqa: E731
            inp, txt, typ, sep = (torch.cat([a_, padl(b_).to(a_.dtype)]) for a_, b_ in zip((inp, txt, typ, sep), alt))
            L = inp.shape[1]
            valid = torch.ones(inp.shape[0], L, dtype=torch.bool, device=dev)
            valid[nb:, :p_] = False
            mask = ((torch.ones(L, L, dtype=torch.bool, device=dev).tril()[None] & valid[:, None, :])
                    | torch.eye(L, dtype=torch.bool, device=dev)[None])[:, None]
            nt1, ty1, se1 = (torch.cat([a_, b_.to(a_.dtype)]) for a_, b_ in zip((nt1, ty1, se1), a1))

        def mix(lg, lg_alt=None):  # -> [n, V] guided logits (float); without guidance: as is
            if lg_alt is not None and guide:  # both: c + (gl - 1)(c - uncond) + (ga - 1)(c - alt)
                lg, a_ = lg.float(), lg_alt.float()
                c = lg[:n]
                return c + (lvl_guide - 1.0) * (c - lg[n:]) + (alt_guide - 1.0) * (c - a_)
            if lg_alt is not None:
                return lg_alt.float() + alt_guide * (lg.float() - lg_alt.float())
            if not guide:
                return lg
            lg = lg.float()
            return lg[n:] + lvl_guide * (lg[:n] - lg[n:])

        def draw(logits, ban=None, t=None, kk=None):
            t = temp if t is None else t
            kk = topk if kk is None else kk
            logits = logits.float() / max(t, 1e-5)
            if ban is not None:  # ban [n, V] bool: codes this take may not draw now
                logits = logits.masked_fill(ban, -float("inf"))
            if kk:
                v, _ = logits.topk(kk, -1)
                logits = logits.masked_fill(logits < v[..., -1:], -float("inf"))
            return torch.multinomial(logits.softmax(-1), 1)[:, 0]

        held = torch.zeros(n, dtype=torch.long, device=dev)  # END draws refused so far, per take

        cache = [] if use_cache else None
        x_in, pos = (inp, txt, typ, sep), 0
        cache_a, x_a, pos_a = ([] if use_cache else None), alt, 0
        last = torch.full((n,), -1, dtype=torch.long)  # per take: the index in rows of its END row
        if sil is not None:
            sil_set = torch.zeros(self.pt.head0.out_features, dtype=torch.bool, device=dev)
            sil_set[sil[0].to(dev)] = True
            run = torch.zeros(n, dtype=torch.long, device=dev)  # silent frames in a row, per take
            if r0:  # a continuation: the silence the spoken start ends with counts towards the limit
                tail = sil_set[torch.stack(rows)[:, 0, 0].clamp(0, len(sil_set) - 1)].flip(0)
                run += int(tail.long().cumprod(0).sum())
        for r in range(r0, r0 + max_frames + 1):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                if fuse:
                    hh = self.hidden(*x_in, cache=cache, pos=pos, mask=mask)[:, -1]
                    h, h_a = hh[:nb], hh[nb:]
                else:
                    h = self.hidden(*x_in, cache=cache, pos=pos)[:, -1]
                    h_a = self.hidden(*x_a, cache=cache_a, pos=pos_a)[:, -1] if two else None
                row = torch.full((n, k), BOS, dtype=torch.long, device=dev)
                lg0 = mix(self.pt.head0(h), self.pt.head0(h_a) if two else None)
                ban = None
                if sil is not None:
                    ban = (run >= sil[1])[:, None] & sil_set[None, : lg0.shape[-1]]
                row[:, 0] = draw(lg0, ban)
                if end_hold:
                    again = (row[:, 0] == GAP) & (held < end_hold)
                    if bool(again.any()):  # refuse END for these takes once more: draw again without it
                        held += again.long()
                        b = torch.zeros_like(lg0, dtype=torch.bool)
                        b[:, GAP] = True
                        redo = draw(lg0, b if ban is None else (ban | b))
                        row[:, 0] = torch.where(again, redo, row[:, 0])
                if sil is not None:
                    run = torch.where(sil_set[row[:, 0].clamp_max(len(sil_set) - 1)], run + 1, torch.zeros_like(run))
                if r > 0:
                    hb = torch.cat([h, h_a]) if two else h  # both streams in one depth batch: half the calls
                    for j in range(k - 1):
                        prev = row[:, : k - 1].clone()
                        lj = self.pt.depth(hb, torch.cat([prev] * (hb.shape[0] // n)))[:, j]
                        row[:, j + 1] = draw(mix(lj[:nb], lj[nb:] if two else None), None, depth_temp,
                                             depth_topk).clamp_max(GAP - 1)
            rows.append(row)
            if on_row is not None:
                on_row(row)
            ended = (row[:, 0] == GAP).cpu() & (last < 0)
            last[ended] = len(rows) - 1
            if bool((last >= 0).all()) or r == r0 + max_frames:
                break
            row_in = row.clone()
            row_in[row_in == GAP] = BOS
            ra = row_in
            if two and not fuse:  # the alt stream (batch n) sees the same new row
                new_a = (row_in[:, None], *a1)
                if use_cache:
                    pos_a += x_a[0].shape[1]
                    x_a = new_a
                else:
                    x_a = tuple(torch.cat([a_, b_], 1) for a_, b_ in zip(x_a, new_a))
            if guide:
                row_in = torch.cat([row_in, row_in])
            if fuse:
                row_in = torch.cat([row_in, ra])
                valid = torch.cat([valid, valid.new_ones(valid.shape[0], 1)], 1)
                mask = valid[:, None, None, :]
            if use_cache:
                pos += x_in[0].shape[1]
                x_in = (row_in[:, None], nt1, ty1, se1)
            else:
                x_in = tuple(torch.cat([a_, b_], 1) for a_, b_ in zip(x_in, (row_in[:, None], nt1, ty1, se1)))
        dd = torch.stack(rows, 1)  # [n, R, K]: row 0 books 1.. are BOS; a take's last row has END (or the cap)
        out = []
        for i in range(n):
            d = dd[i, : int(last[i]) + 1] if last[i] >= 0 else dd[i]
            f = len(d) - 1
            if f <= 0:
                out.append(torch.zeros((0, k), dtype=torch.long, device=dev))
                continue
            x = torch.empty((f, k), dtype=torch.long, device=dev)
            x[:, 0] = d[:f, 0].clamp_max(GAP - 1)
            x[:, 1:] = d[1 : f + 1, 1:]
            out.append(x)
        return out
