#!/usr/bin/env python3
"""Generate the DeepSeek-V4.1 tiny-random safetensors fixture + expected logits.

The Python model below is an independent (pure-Python, no torch) implementation
of the pinned inference semantics at revision
1589ebaad349c28fa53ee02584ff0b48c1728522 (inference/model.py, kernel.py,
convert.py, engram.py), restricted to the tiny config written alongside the
fixture. Weights are deterministic pseudo-random values quantized to the
checkpoint dtypes (FP8 32x32 UE8M0 blocks, packed FP4 1x32 UE8M0, BF16, F32).
No real checkpoint weights are used.

Usage: python3 scripts/deepseek_tiny_fixture.py [OUT_DIR]
OUT_DIR defaults to docs/deepseek/fixtures/tiny (relative to repo root).
"""
import json
import math
import random
import os
import struct
import sys
from pathlib import Path

SEED = 20270102

CFG = {
    "vocab_size": 64,
    "dim": 32,
    "hidden_size": 32,
    "n_layers": 3,
    "n_heads": 4,
    "head_dim": 32,
    "rope_head_dim": 8,
    "q_lora_rank": 32,
    "o_lora_rank": 32,
    "o_groups": 2,
    "moe_inter_dim": 32,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "n_activated_experts": 2,
    "route_scale": 1.5,
    "gate_temp": 1.0,
    "norm_topk_prob": True,
    "swiglu_limit": 10.0,
    "norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "compress_rope_theta": 40000.0,
    "original_seq_len": 64,
    "rope_factor": 16.0,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "window_size": 4,
    "compress_ratios": [0, 2, 2],
    "kv_source_layers": [1],
    "index_source_layers": [1],
    "candidate_source_layer": 1,
    "candidate_topk_blocks": 1,
    "candidate_block_size": 2,
    "index_n_heads": 2,
    "index_head_dim": 32,
    "index_topk": 2,
    "hc_mult": 2,
    "hc_sinkhorn_iters": 3,
    "hc_eps": 1e-6,
    "engram_layer_ids": [1],
    "engram_max_ngram_size": 3,
    "engram_vocab_size": 61,
    "engram_n_heads": 2,
    "engram_head_dim": 32,
    "engram_pad_id": 2,
    "engram_compressed_vocab_size": 40,
    "dtype": "fp8",
    "expert_dtype": "fp4",
}
TOKENS = [3, 17, 42, 9, 27, 5, 61, 12]

# ---------------------------------------------------------------- formats

def e4m3_decode(b):
    sign = -1.0 if b & 0x80 else 1.0
    exp = (b >> 3) & 0xF
    man = b & 0x7
    if exp == 0xF and man == 0x7:
        return float("nan")
    if exp == 0:
        return sign * (man / 8.0) * (2.0 ** -6)
    return sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))

E4M3_VALS = [e4m3_decode(i) for i in range(256)]

def e4m3_encode(v):
    if math.isnan(v):
        return 0x7F
    best, best_err = 0, float("inf")
    for code in range(256):
        val = E4M3_VALS[code]
        if math.isnan(val):
            continue
        err = abs(val - v)
        if err < best_err:
            best, best_err = code, err
    return best

def e8m0_encode_pow2(s):
    if s <= 0:
        return 0
    e = int(round(math.log2(s)))
    return max(0, min(254, e + 127))

def e8m0_decode(b):
    if b == 0xFF:
        return float("nan")
    if b == 0:
        return 0.0
    return 2.0 ** (b - 127)

def pow2_ceil_scale(amax, max_inv):
    x = amax * max_inv
    if x <= 0:
        return 2.0 ** -126
    e = math.ceil(math.log2(x)) if x > 0 else -126
    # exact powers stay (log2 exact in binary fp for powers of two here)
    return max(2.0 ** -126, min(2.0 ** 127, 2.0 ** e))

FP4_TABLE = [0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0]

def fp4_encode(v):
    best, best_err = 0, float("inf")
    for i, t in enumerate(FP4_TABLE):
        err = abs(t - v)
        if err < best_err:
            best, best_err = i, err
    return best

def bf16_encode(v):
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFFFFFF
    return (rounded >> 16) & 0xFFFF

def bf16_decode(h):
    return struct.unpack("<f", struct.pack("<I", h << 16))[0]

# ------------------------------------------------------------- activation quant simulation (kernel.py)

def act_fp8_dequant(x):
    x = list(x)
    for start in range(0, len(x), 32):
        blk = x[start:start+32]
        amax = max(1e-4, max(abs(v) for v in blk))
        s = pow2_ceil_scale(amax, 1.0/448.0)
        for i in range(start, min(start+32, len(x))):
            q = max(-448.0, min(448.0, x[i]/s))
            x[i] = e4m3_decode(e4m3_encode(q)) * s
    return x

def act_fp4_dequant_e8m0(x):
    x = list(x)
    for start in range(0, len(x), 32):
        blk = x[start:start+32]
        amax = max(6.0 * 2.0**-126, max(abs(v) for v in blk))
        s = pow2_ceil_scale(amax, 1.0/6.0)
        for i in range(start, min(start+32, len(x))):
            q = max(-6.0*s, min(6.0*s, x[i]))/s
            x[i] = FP4_TABLE[fp4_encode(q)] * s
    return x

def act_fp4_dequant_e4m3(x, group=16):
    x = list(x)
    for start in range(0, len(x), group):
        blk = x[start:start+group]
        amax = max(6.0 * 2.0**-9, max(abs(v) for v in blk))
        s = e4m3_decode(e4m3_encode(amax/6.0))
        for i in range(start, min(start+group, len(x))):
            if s == 0.0:
                x[i] = 0.0
            else:
                q = max(-6.0*s, min(6.0*s, x[i]))/s
                x[i] = FP4_TABLE[fp4_encode(q)] * s
    return x

# ---------------------------------------------------------------- weight quantization writers

def quant_fp8_block32(mat):  # [rows][cols] f32 -> (bytes, scales bytes, decoded f32)
    rows = len(mat); cols = len(mat[0])
    assert rows % 32 == 0 and cols % 32 == 0
    out = [[0.0]*cols for _ in range(rows)]
    wbytes = bytearray(rows*cols)
    scales = bytearray((rows//32)*(cols//32))
    for rb in range(rows//32):
        for cb in range(cols//32):
            amax = max(abs(mat[r][c]) for r in range(rb*32, rb*32+32) for c in range(cb*32, cb*32+32))
            s = pow2_ceil_scale(amax, 1.0/448.0)
            scales[rb*(cols//32)+cb] = e8m0_encode_pow2(s)
            sd = e8m0_decode(scales[rb*(cols//32)+cb])
            for r in range(rb*32, rb*32+32):
                for c in range(cb*32, cb*32+32):
                    code = e4m3_encode(mat[r][c]/sd)
                    wbytes[r*cols+c] = code
                    out[r][c] = e4m3_decode(code)*sd
    return bytes(wbytes), bytes(scales), out

def quant_fp4_rows(mat):  # [rows][cols] -> (packed bytes, scales bytes, decoded)
    rows = len(mat); cols = len(mat[0])
    assert cols % 32 == 0
    out = [[0.0]*cols for _ in range(rows)]
    packed = bytearray(rows*(cols//2))
    scales = bytearray(rows*(cols//32))
    for r in range(rows):
        for kb in range(cols//32):
            amax = max(abs(mat[r][c]) for c in range(kb*32, kb*32+32))
            s = pow2_ceil_scale(amax, 1.0/6.0)
            scales[r*(cols//32)+kb] = e8m0_encode_pow2(s)
            sd = e8m0_decode(scales[r*(cols//32)+kb])
            for j in range(16):
                lo = fp4_encode(mat[r][kb*32+2*j]/sd)
                hi = fp4_encode(mat[r][kb*32+2*j+1]/sd)
                packed[r*(cols//2)+kb*16+j] = (hi << 4) | lo
                out[r][kb*32+2*j] = FP4_TABLE[lo]*sd
                out[r][kb*32+2*j+1] = FP4_TABLE[hi]*sd
    return bytes(packed), bytes(scales), out

def quant_fp8_rowscales(mat):
    rows = len(mat); cols = len(mat[0])
    assert cols % 32 == 0
    out = [[0.0]*cols for _ in range(rows)]
    vals = bytearray(rows*cols); scales = bytearray(rows*(cols//32))
    for r in range(rows):
        for cb in range(cols//32):
            amax = max(abs(mat[r][c]) for c in range(cb*32, cb*32+32))
            s = pow2_ceil_scale(amax, 1.0/448.0)
            scales[r*(cols//32)+cb] = e8m0_encode_pow2(s)
            sd = e8m0_decode(scales[r*(cols//32)+cb])
            for c in range(cb*32, cb*32+32):
                code = e4m3_encode(mat[r][c]/sd)
                vals[r*cols+c] = code
                out[r][c] = e4m3_decode(code)*sd
    return bytes(vals), bytes(scales), out

def to_bf16_bytes(mat_flat):
    return b"".join(struct.pack("<H", bf16_encode(v)) for v in mat_flat)

def bf16_roundtrip(mat):
    rows = len(mat); cols = len(mat[0])
    return [[bf16_decode(bf16_encode(mat[r][c])) for c in range(cols)] for r in range(rows)]

# ---------------------------------------------------------------- small linear algebra

def matvec(w, x):
    return [sum(w[r][c]*x[c] for c in range(len(x))) for r in range(len(w))]

def rms_norm(x, w, eps):
    inv = 1.0/math.sqrt(sum(v*v for v in x)/len(x) + eps)
    return [x[i]*inv*w[i] for i in range(len(x))]

def rope_freq(pair, rope_dim, theta, original, factor, bf, bs):
    f = theta ** (-(2*pair)/rope_dim)
    if original <= 0:
        return f
    def corrected(rot):
        return rope_dim * math.log(original/(rot*2*math.pi)) / (2*math.log(theta))
    low = max(math.floor(corrected(bf)), 0)
    high = min(math.ceil(corrected(bs)), rope_dim-1)
    ramp = min(1.0, max(0.0, (pair-low)/max(high-low, 1e-3)))
    smooth = 1.0-ramp
    return f/factor*(1-smooth) + f*smooth

def rope_last(x, rope_dim, pos, theta, original):
    x = list(x)
    d = len(x); start = d-rope_dim
    for j in range(rope_dim//2):
        ang = pos * rope_freq(j, rope_dim, theta, original, CFG["rope_factor"], CFG["beta_fast"], CFG["beta_slow"])
        s, c = math.sin(ang), math.cos(ang)
        a, b = x[start+2*j], x[start+2*j+1]
        x[start+2*j] = a*c - b*s
        x[start+2*j+1] = a*s + b*c
    return x

def rope_last_inv(x, rope_dim, pos, theta, original):
    x = list(x)
    d = len(x); start = d-rope_dim
    for j in range(rope_dim//2):
        ang = pos * rope_freq(j, rope_dim, theta, original, CFG["rope_factor"], CFG["beta_fast"], CFG["beta_slow"])
        s, c = math.sin(ang), math.cos(ang)
        a, b = x[start+2*j], x[start+2*j+1]
        x[start+2*j] = a*c + b*s
        x[start+2*j+1] = -a*s + b*c
    return x

def sigmoid(v):
    return 1.0/(1.0+math.exp(-v)) if v >= 0 else math.exp(v)/(1.0+math.exp(v))

def hc_split_sinkhorn(mix, scale, base, hc, iters, eps):
    pre = [sigmoid(mix[j]*scale[0]+base[j])+eps for j in range(hc)]
    post = [2*sigmoid(mix[hc+j]*scale[1]+base[hc+j]) for j in range(hc)]
    comb = [[mix[2*hc+j*hc+k]*scale[2]+base[2*hc+j*hc+k] for k in range(hc)] for j in range(hc)]
    for j in range(hc):
        mx = max(comb[j]); ex = [math.exp(v-mx) for v in comb[j]]; ssum = sum(ex)
        comb[j] = [e/ssum+eps for e in ex]
    def col_norm(c):
        for k in range(hc):
            ssum = sum(c[j][k] for j in range(hc))
            for j in range(hc): c[j][k] /= (ssum+eps)
    def row_norm(c):
        for j in range(hc):
            ssum = sum(c[j])
            c[j] = [v/(ssum+eps) for v in c[j]]
    col_norm(comb)
    for _ in range(iters-1):
        row_norm(comb); col_norm(comb)
    return pre, post, comb

# ---------------------------------------------------------------- engram layout/hash (engram.py)

def is_prime(n):
    if n < 2: return False
    if n % 2 == 0: return n == 2
    d = 3
    while d*d <= n:
        if n % d == 0: return False
        d += 2
    return True

def find_next_prime(start, seen):
    c = start+1
    while not is_prime(c) or c in seen:
        c += 1
    return c

def engram_layouts():
    layouts = []
    seen = set()
    for _ in CFG["engram_layer_ids"]:
        primes = []; current = CFG["engram_vocab_size"]-1
        for _ in range(CFG["engram_max_ngram_size"]-1):
            for _ in range(CFG["engram_n_heads"]):
                current = find_next_prime(current, seen); seen.add(current); primes.append(current)
        offsets = []; acc = 0
        for p in primes:
            offsets.append(acc); acc += p
        layouts.append({"primes": primes, "offsets": offsets, "num": acc})
    return layouts

def engram_hash(history, multipliers, layout, pad_id):
    max_ng = CFG["engram_max_ngram_size"]; heads = CFG["engram_n_heads"]
    pos = len(history)-1
    blocked = False; toks = []
    for shift in range(max_ng):
        src = history[pos-shift] if pos >= shift else -1
        if pos < shift or src == -1:
            blocked = True
        toks.append(pad_id if blocked else src)
    out = [0]*((max_ng-1)*heads)
    rolling = None
    for i, tok in enumerate(toks):
        prod = tok*multipliers[i]
        rolling = prod if i == 0 else (rolling ^ prod)
        if i >= 1:
            base = (i-1)*heads
            for h in range(heads):
                out[base+h] = (rolling % layout["primes"][base+h]) + layout["offsets"][base+h]
    return out

# ---------------------------------------------------------------- reference model

class Ref:
    def __init__(self, weights):
        self.w = weights  # decoded f32 matrices keyed by tensor base name
        self.layouts = engram_layouts()
        # engram multipliers via numpy PCG64 exactly as engram.py
        import numpy as np
        bound = max(1, (2**63-1)//CFG["engram_compressed_vocab_size"]//2)
        self.multipliers = []
        for lid in CFG["engram_layer_ids"]:
            gen = np.random.default_rng(10007*lid)
            vals = gen.integers(low=0, high=bound, size=(CFG["engram_max_ngram_size"],), dtype=np.int64)
            self.multipliers.append([int(v)*2+1 for v in vals])
        self.token_map = [(i*13+5) % CFG["engram_compressed_vocab_size"] for i in range(CFG["vocab_size"])]
        self.pad_id = self.token_map[CFG["engram_pad_id"]]
        self.reset()

    def reset(self):
        self.pos = 0
        self.window_kv = [[] for _ in range(CFG["n_layers"])]
        self.comp_kv_state = [None]*CFG["n_layers"]
        self.comp_score_state = [None]*CFG["n_layers"]
        self.compress_kv = []
        self.index_k = []
        self.engram_hist = []
        self.shared_topk = []
        self.shared_candidates = []

    def hc_mixes(self, h_flat, l, kind):
        fn = self.w[f"layers.{l}.hc_{kind}_fn"]; base = self.w[f"layers.{l}.hc_{kind}_base"]; scale = self.w[f"layers.{l}.hc_{kind}_scale"]
        hc = CFG["hc_mult"]
        rsqrt = 1.0/math.sqrt(sum(v*v for v in h_flat)/len(h_flat) + CFG["norm_eps"])
        mix = [v*rsqrt for v in matvec(fn, h_flat)]
        return hc_split_sinkhorn(mix, scale, base, hc, CFG["hc_sinkhorn_iters"], CFG["hc_eps"])

    def compressor(self, l, x):
        hd = CFG["head_dim"]; ratio = CFG["compress_ratios"][l]
        kv = matvec(self.w[f"layers.{l}.attn.compressor.wkv.weight"], x)
        if ratio == 1:
            return rms_norm(kv, self.w[f"layers.{l}.attn.compressor.norm.weight"], CFG["norm_eps"])
        score = matvec(self.w[f"layers.{l}.attn.compressor.wgate.weight"], x)
        slot = self.pos % ratio
        if self.comp_kv_state[l] is None:
            self.comp_kv_state[l] = [[0.0]*hd for _ in range(ratio)]
            self.comp_score_state[l] = [[float("-inf")]*hd for _ in range(ratio)]
        self.comp_kv_state[l][slot] = kv
        self.comp_score_state[l][slot] = score
        if (self.pos+1) % ratio != 0:
            return None
        pooled = []
        for c in range(hd):
            col = [self.comp_score_state[l][i][c] for i in range(ratio)]
            mx = max(col); ex = [math.exp(v-mx) for v in col]; ssum = sum(ex)
            pooled.append(sum(ex[i]/ssum*self.comp_kv_state[l][i][c] for i in range(ratio)))
        return rms_norm(pooled, self.w[f"layers.{l}.attn.compressor.norm.weight"], CFG["norm_eps"])

    def indexer(self, l, x, qr, latent):
        ratio = CFG["compress_ratios"][l]; pos = self.pos
        theta = CFG["compress_rope_theta"]; original = CFG["original_seq_len"]
        if l in CFG["kv_source_layers"] and latent is not None:
            kk = matvec(self.w[f"layers.{l}.attn.indexer.wk.weight"], latent)
            kn = rms_norm(kk, self.w[f"layers.{l}.attn.indexer.k_norm.weight"], CFG["norm_eps"])
            kn = rope_last(kn, min(CFG["rope_head_dim"], CFG["index_head_dim"]), pos+1-ratio, theta, original)
            kn = act_fp4_dequant_e8m0(kn)
            self.index_k.append(kn)
        ih = CFG["index_n_heads"]; idd = CFG["index_head_dim"]
        visible = min((pos+1)//ratio, len(self.index_k))
        if visible == 0:
            return []
        iq = matvec(self.w[f"layers.{l}.attn.indexer.wq_b.weight"], qr)
        iq = [v for h in range(ih) for v in rope_last(iq[h*idd:(h+1)*idd], min(CFG["rope_head_dim"], idd), pos, theta, original)]
        iq = act_fp4_dequant_e8m0(iq)
        wrow = matvec(self.w[f"layers.{l}.attn.indexer.weights_proj.weight"], x)
        ws = (idd**-0.5)*(ih**-0.5)
        wrow = [v*ws for v in wrow]
        scores = []
        for p in range(visible):
            acc = 0.0
            for h in range(ih):
                dot = sum(iq[h*idd+d]*self.index_k[p][d] for d in range(idd))
                acc += max(dot, 0.0)*wrow[h]
            scores.append(acc)
        full = scores + [float("-inf")]*(len(self.index_k)-visible)
        if CFG["candidate_source_layer"] == l:
            mask = self.select_candidate_blocks(full, visible)
            self.shared_candidates = mask
        elif 0 <= CFG["candidate_source_layer"] < l:
            full = [s if self.shared_candidates[i] else float("-inf") for i, s in enumerate(full)]
        # reference topk over masked row (includes -inf picks), kept iff idx<visible
        take = min(CFG["index_topk"], visible)
        order = sorted(range(visible), key=lambda i: (-full[i], i))[:take]
        order.sort()
        return order

    def select_candidate_blocks(self, scores, visible):
        bs = CFG["candidate_block_size"]; n = len(scores)
        nblocks = (n+bs-1)//bs
        last = (visible-1)//bs
        bscores = []
        for b in range(nblocks):
            vals = [scores[i] for i in range(b*bs, min((b+1)*bs, n)) if i < visible]
            bscores.append(max(vals) if vals else float("-inf"))
        bscores[last] = float("inf")
        order = sorted(range(nblocks), key=lambda b: (-bscores[b], b))[:min(CFG["candidate_topk_blocks"], nblocks)]
        mask = [False]*n
        for b in order:
            if bscores[b] == float("-inf"):
                continue
            for i in range(b*bs, min((b+1)*bs, n)):
                mask[i] = True
        return mask

    def attention(self, l, x):
        hd = CFG["head_dim"]; nh = CFG["n_heads"]; pos = self.pos
        ratio = CFG["compress_ratios"][l]
        theta, original = (CFG["compress_rope_theta"], CFG["original_seq_len"]) if ratio > 0 else (CFG["rope_theta"], 0.0)
        qr = rms_norm(matvec(self.w[f"layers.{l}.attn.wq_a.weight"], x), self.w[f"layers.{l}.attn.q_norm.weight"], CFG["norm_eps"])
        qflat = matvec(self.w[f"layers.{l}.attn.wq_b.weight"], qr)
        q = [rope_last(qflat[h*hd:(h+1)*hd], CFG["rope_head_dim"], pos, theta, original) for h in range(nh)]
        kv = rms_norm(matvec(self.w[f"layers.{l}.attn.wkv.weight"], x), self.w[f"layers.{l}.attn.kv_norm.weight"], CFG["norm_eps"])
        kv = rope_last(kv, CFG["rope_head_dim"], pos, theta, original)
        kv = act_fp8_dequant(kv)
        self.window_kv[l].append(kv)

        compress_idxs = []
        if ratio > 0:
            latent = None
            if l in CFG["kv_source_layers"]:
                latent = self.compressor(l, x)
            latent_pre = latent
            if l in CFG["index_source_layers"]:
                compress_idxs = self.indexer(l, x, qr, latent_pre)
                self.shared_topk = compress_idxs
            else:
                compress_idxs = self.shared_topk
            if latent is not None:
                lat = rope_last(latent, CFG["rope_head_dim"], pos+1-ratio, theta, original)
                lat = act_fp4_dequant_e4m3(lat, 16)
                self.compress_kv.append(lat)

        win_start = max(0, pos-CFG["window_size"]+1)
        scale = hd**-0.5
        o = []
        for h in range(nh):
            rows = [self.window_kv[l][p] for p in range(win_start, pos+1)]
            rows += [self.compress_kv[ci] for ci in compress_idxs if 0 <= ci < len(self.compress_kv)]
            if not rows:
                o.extend([0.0]*hd); continue
            logits = [sum(q[h][d]*r[d] for d in range(hd))*scale for r in rows]
            mx = max(logits)
            ex = [math.exp(v-mx) for v in logits]
            denom = sum(ex) + math.exp(self.w[f"layers.{l}.attn.attn_sink"][h]-mx)
            acc = [sum(ex[i]*rows[i][d] for i in range(len(rows)))/denom for d in range(hd)]
            o.extend(rope_last_inv(acc, CFG["rope_head_dim"], pos, theta, original))
        # grouped wo_a
        groups = CFG["o_groups"]; hpg = nh//groups; ol = CFG["o_lora_rank"]
        grouped = []
        for g in range(groups):
            gin = act_fp8_dequant(o[g*hpg*hd:(g+1)*hpg*hd])
            wall = self.w[f"layers.{l}.attn.wo_a.weight"]
            for r in range(ol):
                grouped.append(sum(wall[g*ol+r][c]*gin[c] for c in range(len(gin))))
        result = matvec(self.w[f"layers.{l}.attn.wo_b.weight"], grouped)
        return result

    def moe(self, l, x):
        dim = CFG["dim"]; inter = CFG["moe_inter_dim"]
        raw = matvec(self.w[f"layers.{l}.ffn.gate.weight"], x)
        # softplus stable: log1p(exp(-|v|)) + max(v,0)
        scores = [math.sqrt(max(v,0.0)+math.log1p(math.exp(-abs(v)))) for v in raw]
        bias = self.w[f"layers.{l}.ffn.gate.bias"]
        order = sorted(range(CFG["n_routed_experts"]), key=lambda e: (-(scores[e]+bias[e]), e))[:CFG["n_activated_experts"]]
        wts = [scores[e] for e in order]
        if CFG["norm_topk_prob"] and len(wts) > 1:
            ssum = sum(wts)+1e-20
            wts = [w/ssum for w in wts]
        wts = [w*CFG["route_scale"] for w in wts]
        def expert(prefix, weight_scale=None):
            g = matvec(self.w[f"{prefix}.w1.weight"], x)
            u = matvec(self.w[f"{prefix}.w3.weight"], x)
            lim = CFG["swiglu_limit"]
            act = []
            for i in range(len(g)):
                gg = min(g[i], lim); uu = max(-lim, min(lim, u[i]))
                act.append(gg*sigmoid(gg)*uu)
            if weight_scale is not None:
                act = [a*weight_scale for a in act]
            return matvec(self.w[f"{prefix}.w2.weight"], act)
        out = expert(f"layers.{l}.ffn.shared_experts")
        for slot, e in enumerate(order):
            eo = expert(f"layers.{l}.ffn.experts.{e}", wts[slot])
            out = [out[i]+eo[i] for i in range(dim)]
        return out

    def engram(self, l, ei, h):
        # h: [hc][dim]
        layout = self.layouts[ei]
        hist = self.engram_hist[ei]
        ids = engram_hash(hist, self.multipliers[ei], layout, self.pad_id)
        self.last_hash_ids = ids
        hd = CFG["engram_head_dim"]
        emb = []
        for row in ids:
            emb.extend(self.w[f"layers.{l}.engram.embed.weight"][row])
        kv = matvec(self.w[f"layers.{l}.engram.wkv.weight"], emb)
        hc = CFG["hc_mult"]; dim = CFG["dim"]
        key = [kv[s*dim:(s+1)*dim] for s in range(hc)]
        value = kv[hc*dim:]
        qw = [a*b for a, b in zip(self.w[f"layers.{l}.engram.q_weight"], self.w[f"layers.{l}.engram.k_weight"])]
        out = []
        for s in range(hc):
            hs, ks, ws = h[s], key[s], qw[s*dim:(s+1)*dim]
            rstd = 1.0/math.sqrt(sum(v*v for v in hs)/dim+CFG["norm_eps"]) * 1.0/math.sqrt(sum(v*v for v in ks)/dim+CFG["norm_eps"])
            dot = sum(hs[d]*ws[d]*ks[d] for d in range(dim))*rstd*dim**-0.5
            sv = math.copysign(math.sqrt(max(abs(dot), 1e-6)), dot)
            gate = sigmoid(sv)
            out.append([hs[d]+gate*value[d] for d in range(dim)])
        return out

    def forward_token(self, token):
        hc = CFG["hc_mult"]; dim = CFG["dim"]
        if CFG["engram_layer_ids"]:
            comp = self.token_map[token]
            # one history per engram layer, all pushed identically
            if not self.engram_hist:
                self.engram_hist = [[] for _ in CFG["engram_layer_ids"]]
        emb = self.w["embed.weight"][token]
        h = [list(emb) for _ in range(hc)]
        pre_mix = [1.0]+[0.0]*(hc-1)
        self.last_hash_ids = None
        hash_by_layer = {}
        for l in range(CFG["n_layers"]):
            if l in CFG["engram_layer_ids"]:
                ei = CFG["engram_layer_ids"].index(l)
                self.engram_hist[ei].append(self.token_map[token])
                h = self.engram(ei=ei, l=l, h=h)
                hash_by_layer[l] = list(self.last_hash_ids)
            flat = [v for stream in h for v in stream]
            attn_pre, attn_post, attn_comb = self.hc_mixes(flat, l, "attn")
            xin = [sum(pre_mix[s]*h[s][d] for s in range(hc)) for d in range(dim)]
            xin = rms_norm(xin, self.w[f"layers.{l}.attn_norm.weight"], CFG["norm_eps"])
            aout = self.attention(l, xin)
            h2 = []
            for s in range(hc):
                h2.append([attn_post[s]*aout[d] + sum(attn_comb[s][k]*h[k][d] for k in range(hc)) for d in range(dim)])
            h = h2
            flat = [v for stream in h for v in stream]
            ffn_pre, ffn_post, ffn_comb = self.hc_mixes(flat, l, "ffn")
            xin2 = [sum(attn_pre[s]*h[s][d] for s in range(hc)) for d in range(dim)]
            xin2 = rms_norm(xin2, self.w[f"layers.{l}.ffn_norm.weight"], CFG["norm_eps"])
            mout = self.moe(l, xin2)
            h = [[ffn_post[s]*mout[d] + sum(ffn_comb[s][k]*h[k][d] for k in range(hc)) for d in range(dim)] for s in range(hc)]
            pre_mix = ffn_pre
        fin = [sum(pre_mix[s]*h[s][d] for s in range(hc)) for d in range(dim)]
        fin = rms_norm(fin, self.w["norm.weight"], CFG["norm_eps"])
        logits = matvec(self.w["head.weight"], fin)
        self.pos += 1
        return logits, hash_by_layer

# ---------------------------------------------------------------- fixture generation

def gen_matrix(rng, rows, cols, scale=0.15):
    return [[rng.gauss(0, scale) for _ in range(cols)] for _ in range(rows)]

def gen_vector(rng, n, scale=0.15, center=0.0):
    return [center+rng.gauss(0, scale) for _ in range(n)]

def build(out_dir):
    rng = random.Random(SEED)
    dim = CFG["dim"]; hd = CFG["head_dim"]; nh = CFG["n_heads"]
    inter = CFG["moe_inter_dim"]
    tensors = {}   # name -> (dtype, shape, bytes)
    decoded = {}   # base name -> f32 nested/flat decoded values

    def put(name, dtype, shape, data):
        tensors[name] = (dtype, shape, data)

    def put_fp8(name, mat):
        wb, sb, dec = quant_fp8_block32(mat)
        put(name+".weight", "F8_E4M3", [len(mat), len(mat[0])], wb)
        put(name+".scale", "F8_E8M0", [len(mat)//32, len(mat[0])//32], sb)
        decoded[name+".weight"] = dec

    def put_fp4(name, mat):
        pb, sb, dec = quant_fp4_rows(mat)
        put(name+".weight", "I8", [len(mat), len(mat[0])//2], pb)
        put(name+".scale", "F8_E8M0", [len(mat), len(mat[0])//32], sb)
        decoded[name+".weight"] = dec

    def put_bf16(name, mat):
        flat = [v for row in mat for v in row] if isinstance(mat[0], list) else list(mat)
        rows = len(mat) if isinstance(mat[0], list) else 1
        cols = len(mat[0]) if isinstance(mat[0], list) else len(mat)
        put(name, "BF16", [rows, cols], to_bf16_bytes(flat))
        if isinstance(mat[0], list):
            decoded[name] = bf16_roundtrip(mat)
            if name.endswith(".weight"):
                decoded[name] = decoded[name]
        else:
            decoded[name] = [bf16_decode(bf16_encode(v)) for v in mat]

    def put_f32(name, vals):
        if isinstance(vals[0], list):
            shape = [len(vals), len(vals[0])]; flat = [v for r in vals for v in r]
        else:
            shape = [len(vals)]; flat = list(vals)
        put(name, "F32", shape, struct.pack("<%df" % len(flat), *flat))
        decoded[name] = vals

    layouts = engram_layouts()
    # --- reference model needs decoded weights; generate in decoded space first via Ref after quantization below.
    # embed/head/norms
    emb = gen_matrix(rng, CFG["vocab_size"], dim, 0.2)
    put_bf16("embed.weight", emb); decoded["embed.weight"] = bf16_roundtrip(emb)
    head = gen_matrix(rng, CFG["vocab_size"], dim, 0.2)
    put_bf16("head.weight", head); decoded["head.weight"] = bf16_roundtrip(head)
    put_bf16("norm.weight", gen_vector(rng, dim, 0.1, 1.0)); decoded["norm.weight"] = [bf16_decode(bf16_encode(v)) for v in decoded["norm.weight"]] if False else decoded["norm.weight"]

    mix_hc = (2+CFG["hc_mult"])*CFG["hc_mult"]
    for l in range(CFG["n_layers"]):
        p = f"layers.{l}"
        put_bf16(f"{p}.attn_norm.weight", gen_vector(rng, dim, 0.1, 1.0))
        put_bf16(f"{p}.ffn_norm.weight", gen_vector(rng, dim, 0.1, 1.0))
        for kind in ("attn", "ffn"):
            put_f32(f"{p}.hc_{kind}_fn", gen_matrix(rng, mix_hc, CFG["hc_mult"]*dim, 0.05))
            put_f32(f"{p}.hc_{kind}_base", gen_vector(rng, mix_hc, 0.1))
            put_f32(f"{p}.hc_{kind}_scale", [0.8, 1.2, 0.9])
        put_f32(f"{p}.attn.attn_sink", gen_vector(rng, nh, 0.5))
        put_fp8(f"{p}.attn.wq_a", gen_matrix(rng, CFG["q_lora_rank"], dim))
        put_bf16(f"{p}.attn.q_norm.weight", gen_vector(rng, CFG["q_lora_rank"], 0.1, 1.0))
        put_fp8(f"{p}.attn.wq_b", gen_matrix(rng, nh*hd, CFG["q_lora_rank"]))
        put_fp8(f"{p}.attn.wkv", gen_matrix(rng, hd, dim))
        put_bf16(f"{p}.attn.kv_norm.weight", gen_vector(rng, hd, 0.1, 1.0))
        put_fp8(f"{p}.attn.wo_a", gen_matrix(rng, CFG["o_groups"]*CFG["o_lora_rank"], nh*hd//CFG["o_groups"]))
        put_fp8(f"{p}.attn.wo_b", gen_matrix(rng, dim, CFG["o_groups"]*CFG["o_lora_rank"]))
        if l in CFG["kv_source_layers"]:
            put_bf16(f"{p}.attn.compressor.wkv.weight", gen_matrix(rng, hd, dim))
            if CFG["compress_ratios"][l] > 1:
                put_bf16(f"{p}.attn.compressor.wgate.weight", gen_matrix(rng, hd, dim))
            put_bf16(f"{p}.attn.compressor.norm.weight", gen_vector(rng, hd, 0.1, 1.0))
        if l in CFG["index_source_layers"]:
            put_fp8(f"{p}.attn.indexer.wq_b", gen_matrix(rng, CFG["index_n_heads"]*CFG["index_head_dim"], CFG["q_lora_rank"]))
            put_bf16(f"{p}.attn.indexer.wk.weight", gen_matrix(rng, CFG["index_head_dim"], hd))
            put_bf16(f"{p}.attn.indexer.k_norm.weight", gen_vector(rng, CFG["index_head_dim"], 0.1, 1.0))
            put_bf16(f"{p}.attn.indexer.weights_proj.weight", gen_matrix(rng, CFG["index_n_heads"], dim, 0.3))
        if l in CFG["engram_layer_ids"]:
            ei = CFG["engram_layer_ids"].index(l)
            rows = layouts[ei]["num"]; ehd = CFG["engram_head_dim"]
            mat = gen_matrix(rng, rows, ehd, 0.2)
            vb, sb, dec = quant_fp8_rowscales(mat)
            put(f"{p}.engram.embed.weight", "F8_E4M3", [rows, ehd], vb)
            put(f"{p}.engram.embed.scale", "F8_E8M0", [rows, ehd//32], sb)
            decoded[f"{p}.engram.embed.weight"] = dec
            ncol = (CFG["engram_max_ngram_size"]-1)*CFG["engram_n_heads"]
            put_fp8(f"{p}.engram.wkv", gen_matrix(rng, dim*(CFG["hc_mult"]+1), ncol*ehd, 0.08))
            put_bf16(f"{p}.engram.q_weight", gen_vector(rng, dim*CFG["hc_mult"], 0.1, 1.0))
            put_bf16(f"{p}.engram.k_weight", gen_vector(rng, dim*CFG["hc_mult"], 0.1, 1.0))
        # MoE
        put_bf16(f"{p}.ffn.gate.weight", gen_matrix(rng, CFG["n_routed_experts"], dim, 0.3))
        put_f32(f"{p}.ffn.gate.bias", gen_vector(rng, CFG["n_routed_experts"], 0.3))
        put_fp8(f"{p}.ffn.shared_experts.w1", gen_matrix(rng, inter, dim))
        put_fp8(f"{p}.ffn.shared_experts.w3", gen_matrix(rng, inter, dim))
        put_fp8(f"{p}.ffn.shared_experts.w2", gen_matrix(rng, dim, inter))
        for e in range(CFG["n_routed_experts"]):
            put_fp4(f"{p}.ffn.experts.{e}.w1", gen_matrix(rng, inter, dim))
            put_fp4(f"{p}.ffn.experts.{e}.w3", gen_matrix(rng, inter, dim))
            put_fp4(f"{p}.ffn.experts.{e}.w2", gen_matrix(rng, dim, inter))

    # Derived engram inputs are NOT stored as checkpoint tensors anymore:
    # the Rust loader derives the hash multipliers exactly from config
    # (NumPy PCG64 port) and takes the compressed-token map from the caller
    # (from a tokenizer) or a legacy tensor. expected.json records both as
    # reference expectations for the test.
    token_map = [(i*13+5) % CFG["engram_compressed_vocab_size"] for i in range(CFG["vocab_size"])]
    import numpy as np
    bound = max(1, (2**63-1)//CFG["engram_compressed_vocab_size"]//2)
    mults = []
    for lid in CFG["engram_layer_ids"]:
        gen = np.random.default_rng(10007*lid)
        vals = gen.integers(low=0, high=bound, size=(CFG["engram_max_ngram_size"],), dtype=np.int64)
        mults.extend(int(v)*2+1 for v in vals)

    # config num_embeddings for Rust layout validation
    cfg_out = dict(CFG)
    cfg_out["engram_num_embeddings"] = [lay["num"] for lay in layouts]
    cfg_out["hidden_size"] = dim
    cfg_out["num_attention_heads"] = nh
    cfg_out["num_key_value_heads"] = 1
    cfg_out["n_shared_experts"] = 1

    # decoded weights for reference: keys in decoded use full tensor names with .weight where applicable.
    # Ref expects e.g. layers.0.hc_attn_fn (flat list) fine; attn matrices keyed f"{p}.attn.wq_a.weight" -> decoded has that via put_fp8 name+".weight" ✓
    # gate.weight decoded via bf16 put: key f"{p}.ffn.gate.weight" ✓
    # engram embed decoded key f"{p}.engram.embed.weight" ✓ ; engram wkv via put_fp8 -> f"{p}.engram.wkv.weight" ✓
    for kname in list(decoded.keys()):
        pass
    ref = Ref(decoded)
    all_logits = []
    hash_ids = {}
    for tok in TOKENS:
        logits, by_layer = ref.forward_token(tok)
        all_logits.append(logits)
        for l, ids in by_layer.items():
            hash_ids.setdefault(str(l), []).append(ids)

    # write safetensors (single shard)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    header = {}
    offset = 0
    payload = bytearray()
    for name in sorted(tensors.keys()):
        dtype, shape, data = tensors[name]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset+len(data)]}
        payload.extend(data)
        offset += len(data)
    header_json = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    header_json += b" " * (-len(header_json) % 8)  # 8-align payload start (safetensors convention)
    blob = struct.pack("<Q", len(header_json)) + header_json + bytes(payload)
    (out_dir/"model.safetensors").write_bytes(blob)
    (out_dir/"config.json").write_text(json.dumps(cfg_out, indent=1, sort_keys=True))
    expected = {
        "tokens": TOKENS,
        "logits": all_logits,
        "engram_hash_ids_by_layer": hash_ids,
        "engram_token_map": token_map,
        "engram_multipliers": mults,
        "tensor_count": len(tensors),
        "config": cfg_out,
    }
    (out_dir/"expected.json").write_text(json.dumps(expected))
    print(f"wrote {out_dir}/model.safetensors ({len(blob)} bytes, {len(tensors)} tensors)")
    print("last-position logits[:4]:", all_logits[-1][:4])

if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "docs/deepseek/fixtures/tiny")
