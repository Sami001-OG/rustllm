#!/usr/bin/env python3
"""Generate a tiny deterministic synthetic Qwen4 Q4_K_M split-GGUF fixture.

This fixture mirrors the pinned Qwen4 Q4_K_M tensor layout/types used by the
core synthetic tests (57 tensors; Q4_K experts, Q8_0/BF16/F32 dense tensors,
IQ4_NL PLE table; hidden 256, 2 layers, 4 experts top-2, padded PLE rows 512)
and adds minimal GPT-2 tokenizer metadata (128 tokens; ASCII bytes 33..126)
so the opt-in `rustllm` CLI `qwen4` path can be smoke-tested without any real
model download. It is NOT a real Qwen4 tokenizer or checkpoint and encodes no
upstream numerical claim; use only for local CLI/plumbing tests.

Usage: python3 scripts/qwen4_synthetic_cli_fixture.py OUT_DIR
Writes OUT_DIR/fixture-00001-of-00002.gguf (metadata-only) and
OUT_DIR/fixture-00002-of-00002.gguf (all tensors); prints shard 0 path.
"""
import json, math, os, random, struct, sys, shutil
from pathlib import Path

def put_str(b,s):
    x=s.encode(); b.extend(struct.pack('<Q',len(x))); b.extend(x)
def m_str(k,v):
    b=bytearray(); put_str(b,v); return (k,8,bytes(b))
def m_u32(k,v): return (k,4,struct.pack('<I',v))
def m_u16(k,v): return (k,2,struct.pack('<H',v))
def m_i32(k,v): return (k,5,struct.pack('<i',v))
def m_f32(k,v): return (k,6,struct.pack('<f',v))
def m_arr(k,etype,payload): return (k,9,struct.pack('<I',etype)+struct.pack('<Q',payload[0])+payload[1])
def m_arr_i32(k,vals): return m_arr(k,5,(len(vals),b''.join(struct.pack('<i',v) for v in vals)))
def m_arr_bool(k,vals): return m_arr(k,7,(len(vals),bytes(1 if v else 0 for v in vals)))
def m_arr_i64(k,vals): return m_arr(k,11,(len(vals),b''.join(struct.pack('<q',v) for v in vals)))
def m_arr_str(k,vals):
    b=bytearray()
    for v in vals: put_str(b,v)
    return m_arr(k,8,(len(vals),bytes(b)))

def attach_build(meta, tensors):
    # meta [(k,type,value)], tensors [(name,dims,type_id,data)]
    out=bytearray(b'GGUF'+struct.pack('<I',3)+struct.pack('<Q',len(tensors))+struct.pack('<Q',len(meta)))
    for k,t,v in meta:
        put_str(out,k); out.extend(struct.pack('<I',t)); out.extend(v)
    # compute offsets
    offs=[]; cur=0
    for name,dims,ty,data in tensors:
        cur=(cur+31)&~31; offs.append(cur); cur+=len(data)
    for (name,dims,ty,data),off in zip(tensors,offs):
        put_str(out,name); out.extend(struct.pack('<I',len(dims)))
        for d in dims: out.extend(struct.pack('<Q',d))
        out.extend(struct.pack('<I',ty)); out.extend(struct.pack('<Q',off))
    data_start=(len(out)+31)&~31
    out.extend(b'\0'*(data_start-len(out)+cur))
    for (name,dims,ty,data),off in zip(tensors,offs):
        out[data_start+off:data_start+off+len(data)]=data
    return bytes(out)

def half(v): return struct.pack('<e',v)
def f16_rt(v): return struct.unpack('<e',struct.pack('<e',v))[0]
def bf16_bits(v):
    bits=struct.unpack('<I',struct.pack('<f',v))[0]
    return ((bits+0x8000)&0xffffffff)>>16
def f32v(vals): return b''.join(struct.pack('<f',v) for v in vals)
def bf16v(vals): return b''.join(struct.pack('<H',bf16_bits(v)) for v in vals)
def q8(rows,cols,amp,rng):
    assert cols%32==0
    out=bytearray()
    for _ in range(rows):
        for _ in range(cols//32):
            vals=[rng.uniform(-amp,amp) for _ in range(32)]
            amax=max(abs(v) for v in vals); d=amax/127.0; inv=1.0/d if d else 0.0
            out+=half(d)
            for v in vals:
                q=max(-127,min(127,int(round(v*inv))))
                out+=struct.pack('<b',q)
    return bytes(out)
def bf16_m(rows,cols,amp,rng): return bf16v([rng.uniform(-amp,amp) for _ in range(rows*cols)])
def f32_m(rows,cols,amp,rng): return f32v([rng.uniform(-amp,amp) for _ in range(rows*cols)])
def q4k(rows,cols,rng):
    assert cols%256==0
    d=half(0.012); dm=half(0.02); scales=bytes([1,1,1,1,4,4,4,4,0x41,0x41,0x41,0x41])
    out=bytearray()
    for _ in range(rows*(cols//256)):
        out+=d+dm+scales+bytes(rng.randrange(256) for _ in range(128))
    return bytes(out)
def iq4(rows,cols,rng):
    assert cols%32==0
    d=half(0.005); out=bytearray()
    for _ in range(rows*(cols//32)):
        out+=d+bytes(rng.randrange(256) for _ in range(16))
    return bytes(out)
def folded_norm(n,rng): return f32v([1.0+rng.uniform(-0.12,0.12) for _ in range(n)])

def build(path):
    rng=random.Random(0x51A74E1D)
    T=[]; H=256; V=128; HD=512; LOW=32
    def add(name,dims,ty,data): T.append((name,dims,ty,data))
    add('token_embd.weight',[H,V],8,q8(V,H,0.16,rng))
    add('output.weight',[H,V],8,q8(V,H,0.12,rng))
    add('output_hc_norm.weight',[HD],0,folded_norm(HD,rng))
    add('output_hc_down.weight',[HD,LOW],30,bf16_m(LOW,HD,0.05,rng))
    add('output_hc_up.weight',[LOW,HD],30,bf16_m(HD,LOW,0.05,rng))
    add('per_layer_token_embd.weight',[64,512],20,iq4(512,64,rng))
    for layer in (0,1):
        p=f'blk.{layer}.'
        add(p+'hc_attn_norm.weight',[HD],0,folded_norm(HD,rng))
        add(p+'hc_ffn_norm.weight',[HD],0,folded_norm(HD,rng))
        add(p+'hc_attn_down_inject.weight',[HD,LOW+2],8,q8(LOW+2,HD,0.05,rng))
        add(p+'hc_ffn_down_inject.weight',[HD,LOW+2],30,bf16_m(LOW+2,HD,0.05,rng))
        add(p+'hc_attn_up.weight',[LOW,HD],8,q8(HD,LOW,0.05,rng))
        add(p+'hc_ffn_up.weight',[LOW,HD],30,bf16_m(HD,LOW,0.05,rng))
        add(p+'ffn_gate_inp.weight',[H,4],0,f32_m(4,H,0.10,rng))
        add(p+'ffn_gate_inp_shexp.weight',[H],0,f32_m(1,H,0.10,rng))
        add(p+'ffn_gate_exps.weight',[H,256,4],12,q4k(256*4,H,rng))
        add(p+'ffn_up_exps.weight',[H,256,4],12,q4k(256*4,H,rng))
        add(p+'ffn_down_exps.weight',[256,H,4],12,q4k(H*4,256,rng))
        add(p+'ffn_gate_shexp.weight',[H,32],8,q8(32,H,0.06,rng))
        add(p+'ffn_up_shexp.weight',[H,32],8,q8(32,H,0.06,rng))
        add(p+'ffn_down_shexp.weight',[32,H],8,q8(H,32,0.06,rng))
        if layer==0:
            add(p+'attn_qkv_gate.weight',[H,96],8,q8(96,H,0.06,rng))
            add(p+'ssm_conv1d.weight',[4,64],0,f32_m(64,4,0.20,rng))
            add(p+'ssm_beta_alpha.weight',[H,16],30,bf16_m(16,H,0.06,rng))
            add(p+'ssm_a',[8],0,f32_m(1,8,0.20,rng))
            add(p+'ssm_dt.bias',[8],0,f32_m(1,8,0.20,rng))
            add(p+'ssm_norm.weight',[4],0,f32v([0.9+rng.uniform(-0.1,0.1) for _ in range(4)]))
            add(p+'ssm_out.weight',[32,H],8,q8(H,32,0.06,rng))
        else:
            add(p+'attn_q.weight',[H,128],8,q8(128,H,0.06,rng))
            add(p+'attn_k.weight',[H,8],8,q8(8,H,0.06,rng))
            add(p+'attn_v.weight',[H,8],8,q8(8,H,0.06,rng))
            add(p+'attn_output.weight',[64,H],8,q8(H,64,0.06,rng))
            add(p+'attn_q_norm.weight',[8],0,folded_norm(8,rng))
            add(p+'attn_k_norm.weight',[8],0,folded_norm(8,rng))
            add(p+'indexer.q_proj.weight',[H,8],30,bf16_m(8,H,0.06,rng))
            add(p+'indexer.k_proj.weight',[H,8],30,bf16_m(8,H,0.06,rng))
            add(p+'indexer.q_norm.weight',[8],0,folded_norm(8,rng))
            add(p+'indexer.k_norm.weight',[8],0,folded_norm(8,rng))
            add(p+'ple_key.weight',[H,HD],8,q8(HD,H,0.06,rng))
            add(p+'ple_value.weight',[H,H],8,q8(H,H,0.06,rng))
            add(p+'ple_conv1d.weight',[4,HD],30,bf16v([rng.uniform(-0.1,0.1) for _ in range(HD*4)]))
            add(p+'ple_norm_conv.weight',[HD],0,folded_norm(HD,rng))
            add(p+'ple_norm_key.weight',[HD],0,folded_norm(HD,rng))
            add(p+'ple_norm_query.weight',[HD],0,folded_norm(HD,rng))
    assert len(T)==57,len(T)
    meta=[
        m_str('general.architecture','qwen4exp'), m_str('general.name','Qwen4 synthetic quant'),
        m_u32('general.file_type',15), m_u32('general.alignment',32),
        m_u32('qwen4exp.block_count',2), m_u32('qwen4exp.context_length',64), m_u32('qwen4exp.embedding_length',256),
        m_u32('qwen4exp.attention.head_count',8), m_u32('qwen4exp.attention.head_count_kv',1),
        m_u32('qwen4exp.attention.key_length',8), m_u32('qwen4exp.attention.value_length',8),
        m_u32('qwen4exp.rope.dimension_count',8), m_arr_i32('qwen4exp.rope.dimension_sections',[2,2,0,0]),
        m_f32('qwen4exp.rope.freq_base',1_000_000.0), m_f32('qwen4exp.attention.layer_norm_rms_epsilon',1e-6),
        m_u32('qwen4exp.full_attention_interval',2), m_arr_bool('qwen4exp.attention.recurrent_layers',[True,False]),
        m_arr_i32('qwen4exp.attention.compress_ratios',[0,2]),
        m_u32('qwen4exp.expert_count',4), m_u32('qwen4exp.expert_used_count',2),
        m_u32('qwen4exp.expert_feed_forward_length',256), m_u32('qwen4exp.expert_shared_feed_forward_length',32),
        m_u32('qwen4exp.ssm.conv_kernel',4), m_u32('qwen4exp.ssm.state_size',4),
        m_u32('qwen4exp.ssm.group_count',4), m_u32('qwen4exp.ssm.time_step_rank',8), m_u32('qwen4exp.ssm.inner_size',32),
        m_u32('qwen4exp.hyper_connection.count',2), m_u32('qwen4exp.hyper_connection.low_rank',32),
        m_u32('qwen4exp.attention.indexer.head_count',1), m_u32('qwen4exp.attention.indexer.key_length',8),
        m_u32('qwen4exp.attention.indexer.top_k',4),
        m_arr_i32('qwen4exp.ple.layers',[1]), m_u32('qwen4exp.ple.ngram_size',3),
        m_u32('qwen4exp.ple.heads_per_ngram',2), m_u32('qwen4exp.ple.conv_kernel',4),
        m_u32('qwen4exp.ple.eos_token_id',1), m_u32('qwen4exp.ple.image_token_id',2),
        m_u32('qwen4exp.embedding_length_per_layer_input',64),
        m_arr_i64('qwen4exp.ple.layer_multipliers',[123,456,789]),
        m_arr_i64('qwen4exp.ple.head_offsets',[0,101,204,311]),
        m_arr_i64('qwen4exp.ple.head_vocab_sizes',[101,103,107,109]),
    ]
    # Minimal GPT-2 byte alphabet subset in 128 tokens for ASCII prompt "hi".
    tokens=[]
    for i in range(V):
        if 33 <= i <= 126: tokens.append(chr(i))
        else: tokens.append(f'<t{i}>')
    meta += [
        m_str('tokenizer.ggml.model','gpt2'),
        m_str('tokenizer.ggml.pre','gpt2'),
        m_arr_str('tokenizer.ggml.tokens',tokens),
        m_arr_str('tokenizer.ggml.merges',[]),
    ]
    # shard0 metadata-only, shard1 tensors
    meta0=meta+[m_u16('split.no',0),m_u16('split.count',2),m_i32('split.tensors.count',len(T))]
    meta1=[m_u16('split.no',1),m_u16('split.count',2),m_i32('split.tensors.count',len(T))]
    p0=path/f'fixture-00001-of-00002.gguf'; p1=path/f'fixture-00002-of-00002.gguf'
    p0.write_bytes(attach_build(meta0,[])); p1.write_bytes(attach_build(meta1,T))
    return p0

if __name__=='__main__':
    out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
    print(build(out))
