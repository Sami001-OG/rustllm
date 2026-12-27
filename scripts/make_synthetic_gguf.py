#!/usr/bin/env python3
"""Generate a tiny synthetic dense F32 GGUF v3 fixture for headless CI checks.

Usage: python3 scripts/make_synthetic_gguf.py /tmp/rustllm_synthetic.gguf
No model downloads or external assets are needed.
"""
import struct
import sys

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_F32 = 0
GGUF_TYPE_Q8_0 = 8


def p_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b))
    buf += b


def kv(buf: bytearray, key: str, ty: int, payload: bytes) -> None:
    p_str(buf, key)
    buf += struct.pack("<I", ty)
    buf += payload


def kv_u32(buf: bytearray, key: str, v: int) -> None:
    kv(buf, key, GGUF_TYPE_UINT32, struct.pack("<I", v))


def kv_f32(buf: bytearray, key: str, v: float) -> None:
    kv(buf, key, GGUF_TYPE_FLOAT32, struct.pack("<f", v))


def kv_str(buf: bytearray, key: str, v: str) -> None:
    payload = bytearray()
    p_str(payload, v)
    kv(buf, key, GGUF_TYPE_STRING, bytes(payload))


def lcg(state: int):
    state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    return state, (state >> 32) & 0xFFFFFFFF


def rand_f32(n: int, amp: float, state: int):
    out = []
    for _ in range(n):
        state, r = lcg(state)
        out.append(((r / 0xFFFFFFFF) * 2.0 - 1.0) * amp)
    return struct.pack(f"<{n}f", *out), state


def make_model() -> bytes:
    n_embd, n_ffn, n_head, n_head_kv, vocab, layers = 64, 128, 2, 2, 32, 2
    hd = n_embd // n_head
    kv_dim = n_head_kv * hd
    state = 0x1234ABCD
    tensors = []

    def add(name, dims, ty, data):
        tensors.append((name, dims, ty, data))

    data, state = rand_f32(vocab * n_embd, 0.35, state)
    add("token_embd.weight", [n_embd, vocab], GGUF_TYPE_F32, data)
    ones = struct.pack(f"<{n_embd}f", *([1.0] * n_embd))
    for l in range(layers):
        p = f"blk.{l}"
        add(f"{p}.attn_norm.weight", [n_embd], GGUF_TYPE_F32, ones)
        for suffix, rows, cols in [
            ("attn_q.weight", n_embd, n_embd),
            ("attn_k.weight", kv_dim, n_embd),
            ("attn_v.weight", kv_dim, n_embd),
            ("attn_output.weight", n_embd, n_embd),
        ]:
            data, state = rand_f32(rows * cols, 0.35, state)
            add(f"{p}.{suffix}", [n_embd, rows], GGUF_TYPE_F32, data)
        add(f"{p}.ffn_norm.weight", [n_embd], GGUF_TYPE_F32, ones)
        for suffix, rows, cols in [
            ("ffn_gate.weight", n_ffn, n_embd),
            ("ffn_up.weight", n_ffn, n_embd),
            ("ffn_down.weight", n_embd, n_ffn),
        ]:
            data, state = rand_f32(rows * cols, 0.35, state)
            add(f"{p}.{suffix}", [cols, rows], GGUF_TYPE_F32, data)
    add("output_norm.weight", [n_embd], GGUF_TYPE_F32, ones)
    data, state = rand_f32(vocab * n_embd, 0.35, state)
    add("output.weight", [n_embd, vocab], GGUF_TYPE_F32, data)

    meta = bytearray()
    kv_str(meta, "general.architecture", "llama")
    kv_u32(meta, "llama.block_count", layers)
    kv_u32(meta, "llama.embedding_length", n_embd)
    kv_u32(meta, "llama.feed_forward_length", n_ffn)
    kv_u32(meta, "llama.attention.head_count", n_head)
    kv_u32(meta, "llama.attention.head_count_kv", n_head_kv)
    kv_u32(meta, "llama.rope.dimension_count", hd)
    kv_f32(meta, "llama.rope.freq_base", 10000.0)
    kv_f32(meta, "llama.attention.layer_norm_rms_epsilon", 1e-5)
    kv_u32(meta, "llama.context_length", 128)
    kv_u32(meta, "general.alignment", 32)

    offsets = []
    cursor = 0
    for _, _, _, data in tensors:
        cursor = (cursor + 31) // 32 * 32
        offsets.append(cursor)
        cursor += len(data)
    infos = bytearray()
    for i, (name, dims, ty, _) in enumerate(tensors):
        p_str(infos, name)
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", ty)
        infos += struct.pack("<Q", offsets[i])
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", 11)
    out += meta
    out += infos
    data_start = (len(out) + 31) // 32 * 32
    out += b"\0" * (data_start - len(out))
    for (_, _, _, data), off in zip(tensors, offsets):
        out += b"\0" * (data_start + off - len(out))
        out += data
    out += b"\0" * 32
    return bytes(out)


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: make_synthetic_gguf.py OUTPUT.gguf", file=sys.stderr)
        raise SystemExit(2)
    with open(sys.argv[1], "wb") as f:
        f.write(make_model())
    print(f"wrote synthetic GGUF fixture: {sys.argv[1]}")


if __name__ == "__main__":
    main()
