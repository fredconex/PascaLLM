"""Write a tiny random NemoChonk GGUF (self-contained GGUF v3 writer, no third-party code).

usage: python3 gen_tiny.py out.gguf [f32|mxfp4|q8]
  f32   every tensor in F32
  mxfp4 expert tensors, attn_output and dense ffn_up stored as MXFP4 (the file holds the
        packed blocks; weights_deq.npz holds the exact values they decode to)
  q8    same tensors as Q8_0
Also writes weights.npz next to the output (the matrices the reference should use).
"""
import struct, sys, os
import numpy as np

DIM, NL, H, HD, NH, IH, ID, NE, NU, LAT, FF, DFF, V = 128, 4, 2, 64, 2, 2, 32, 6, 2, 64, 96, 160, 300
TOPK = int(os.environ.get("TOPK", "4"))
out = sys.argv[1]
kind = sys.argv[2] if len(sys.argv) > 2 else 'f32'
here = os.path.dirname(os.path.abspath(out))
rng = np.random.default_rng(1234)

def sig(x): return 1 / (1 + np.exp(-x))

W = {}
def lin(name, rows, cols, s=None):
    s = s or (1.0 / np.sqrt(cols))
    W[name] = (rng.standard_normal((rows, cols)) * s).astype(np.float32)
def vec(name, n, base=0.0, s=0.1):
    W[name] = (base + rng.standard_normal(n) * s).astype(np.float32)

W['token_embd.weight'] = (rng.standard_normal((V, DIM)) * 0.5).astype(np.float32)
lin('output.weight', V, DIM)
vec('output_norm.weight', DIM, 1.0)
W['hc_head_read.weight'] = sig(rng.standard_normal(3)).astype(np.float32)

pattern = ['ME', 'M-', '*E', 'M']
for i, p in enumerate(pattern):
    b = f'blk.{i}.'
    vec(b + 'attn_norm.weight', DIM, 1.0)
    W[b + 'hc_attn_read.weight'] = sig(rng.standard_normal(3)).astype(np.float32)
    W[b + 'hc_attn_write.weight'] = (2 * sig(rng.standard_normal(3))).astype(np.float32)
    W[b + 'hc_attn_mix.weight'] = np.diag(1 - 0.9 * sig(-rng.standard_normal(3))).astype(np.float32)
    if p[0] == 'M':
        lin(b + 'attn_q.weight', H * 128, DIM)
        lin(b + 'attn_k.weight', H * 128 * 3, DIM)
        lin(b + 'attn_v.weight', 64 * H * 3, DIM)
        lin(b + 'attn_output.weight', DIM, 64 * H)
        lin(b + 'attn_gate.weight', 64 * H, DIM)
        ch = H * (128 + 3 * (128 + 64))
        W[b + 'ssm_conv1d.weight'] = (rng.standard_normal((ch, 4)) * 0.4).astype(np.float32)
        lin(b + 'ssm_alpha.weight', H, DIM)
        lin(b + 'ssm_beta.weight', H * 3, DIM)
        W[b + 'ssm_a.weight'] = (-np.exp(rng.standard_normal(H) * 0.3)).astype(np.float32)
        W[b + 'ssm_dt.bias'] = (rng.standard_normal(H) * 0.3).astype(np.float32)
        vec(b + 'ssm_norm.weight', 64 * H, 1.0)
    else:
        lin(b + 'attn_q.weight', NH * HD, DIM)
        lin(b + 'attn_k.weight', HD, DIM)
        lin(b + 'attn_v.weight', HD, DIM)
        lin(b + 'attn_output.weight', DIM, NH * HD)
        vec(b + 'indexer.q_norm.weight', DIM, 1.0); vec(b + 'indexer.q_norm.bias', DIM)
        vec(b + 'indexer.k_norm.weight', ID, 1.0); vec(b + 'indexer.k_norm.bias', ID)
        lin(b + 'indexer.attn_q_b.weight', ID * IH, DIM)
        lin(b + 'indexer.attn_k.weight', ID, DIM)
        lin(b + 'indexer.proj.weight', IH, DIM)
    if len(p) > 1:
        vec(b + 'ffn_norm.weight', DIM, 1.0)
        W[b + 'hc_ffn_read.weight'] = sig(rng.standard_normal(3)).astype(np.float32)
        W[b + 'hc_ffn_write.weight'] = (2 * sig(rng.standard_normal(3))).astype(np.float32)
        W[b + 'hc_ffn_mix.weight'] = np.diag(1 - 0.9 * sig(-rng.standard_normal(3))).astype(np.float32)
        if p[1] == '-':
            lin(b + 'ffn_up.weight', DFF, DIM)
            lin(b + 'ffn_down.weight', DIM, DFF)
        else:
            W[b + 'hc_moe_read.weight'] = sig(rng.standard_normal(3)).astype(np.float32)
            vec(b + 'ffn_pre_exp_norm.weight', DIM, 1.0)
            lin(b + 'ffn_gate_inp.weight', NE, DIM, 0.5)
            vec(b + 'exp_probs_b.bias', NE, 0.0, 0.2)
            lin(b + 'ffn_latent_down.weight', LAT, DIM)
            lin(b + 'ffn_latent_up.weight', DIM, LAT)
            vec(b + 'ffn_routed_norm.weight', LAT, 1.0)
            W[b + 'ffn_up_exps.weight'] = (rng.standard_normal((NE, FF, LAT)) * 3.0 / np.sqrt(LAT)).astype(np.float32)
            W[b + 'ffn_down_exps.weight'] = (rng.standard_normal((NE, LAT, FF)) / np.sqrt(FF)).astype(np.float32)
            lin(b + 'ffn_up_shexp.weight', FF, DIM, 3.0 / np.sqrt(DIM))
            lin(b + 'ffn_down_shexp.weight', DIM, FF)

KV = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)

def mxfp4_pack(x):
    shp = x.shape
    xb = x.reshape(-1, 32).astype(np.float64)
    amax = np.abs(xb).max(axis=1)
    e = np.floor(np.log2(np.maximum(amax, 1e-30) / 6.0)).astype(np.int64) + 1
    e = np.clip(e + 127, 2, 254)
    scale = np.exp2((e - 127).astype(np.float64))
    vals = xb / scale[:, None] * 2
    idx = np.abs(vals[:, :, None] - KV[None, None, :]).argmin(axis=2)
    deq = KV[idx] * 0.5 * scale[:, None]
    raw = np.zeros((xb.shape[0], 17), dtype=np.uint8)
    raw[:, 0] = e.astype(np.uint8)
    raw[:, 1:] = (idx[:, :16] & 15).astype(np.uint8) | (idx[:, 16:].astype(np.uint8) << 4)
    return raw.reshape(shp[:-1] + (shp[-1] // 32 * 17,)), deq.reshape(shp).astype(np.float32)

def q8_pack(x):
    shp = x.shape
    xb = x.reshape(-1, 32).astype(np.float64)
    d = np.abs(xb).max(axis=1) / 127
    d16 = d.astype(np.float16)
    dd = d16.astype(np.float64)
    q = np.where(dd[:, None] > 0, np.rint(xb / np.where(dd[:, None] > 0, dd[:, None], 1)), 0).astype(np.int8)
    raw = np.zeros((xb.shape[0], 34), dtype=np.uint8)
    raw[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    raw[:, 2:] = q.view(np.uint8)
    deq = (q.astype(np.float64) * dd[:, None]).astype(np.float32)
    return raw.reshape(shp[:-1] + (shp[-1] // 32 * 34,)), deq.reshape(shp)

def quantized(name):
    sel = os.environ.get('QSEL')
    if sel: return kind != 'f32' and sel in name
    return kind != 'f32' and ('_exps' in name or 'attn_output' in name or name.endswith('ffn_up.weight') or name.endswith('ffn_up_shexp.weight'))

# ---- GGUF v3 writer
def s(x):
    b = x.encode()
    return struct.pack('<Q', len(b)) + b
kvs = []
def kv_u32(k, v): kvs.append(s(k) + struct.pack('<II', 4, v))
def kv_f32(k, v): kvs.append(s(k) + struct.pack('<If', 6, v))
def kv_bool(k, v): kvs.append(s(k) + struct.pack('<IB', 7, 1 if v else 0))
def kv_str(k, v): kvs.append(s(k) + struct.pack('<I', 8) + s(v))
def kv_arr_i32(k, vals): kvs.append(s(k) + struct.pack('<IIQ', 9, 5, len(vals)) + b''.join(struct.pack('<i', x) for x in vals))

P = 'nemochonk.'
kv_str('general.architecture', 'nemochonk')
kv_str('general.name', 'tiny-nemochonk')
kv_u32(P + 'block_count', NL)
kv_u32(P + 'embedding_length', DIM)
kv_u32(P + 'context_length', 256)
kv_u32(P + 'attention.head_count', NH)
kv_arr_i32(P + 'attention.head_count_kv', [0, 0, 1, 0])
kv_u32(P + 'attention.key_length', HD)
kv_f32(P + 'attention.layer_norm_rms_epsilon', 1e-5)
kv_f32(P + 'attention.layer_norm_epsilon', 1e-5)
kv_u32(P + 'attention.indexer.head_count', IH)
kv_u32(P + 'attention.indexer.key_length', ID)
kv_u32(P + 'attention.indexer.top_k', TOPK)
kv_u32(P + 'ssm.conv_kernel', 4)
kv_u32(P + 'ssm.inner_size', 64 * H)
kv_u32(P + 'ssm.state_size', 128)
kv_u32(P + 'ssm.time_step_rank', H)
kv_u32(P + 'ssm.group_count', H)
kv_u32(P + 'hyper_connection.count', 3)
kv_u32(P + 'moe_latent_size', LAT)
kv_u32(P + 'expert_shared_count', 1)
kv_f32(P + 'expert_weights_scale', 2.5)
kv_bool(P + 'expert_weights_norm', True)
kv_u32(P + 'expert_gating_func', 2)
kv_u32(P + 'expert_count', NE)
kv_u32(P + 'expert_used_count', NU)
kv_arr_i32(P + 'expert_feed_forward_length', [FF, 0, FF, 0])
kv_str(P + 'router_bias_space', 'score')
kv_u32(P + 'nextn_predict_layers', 0)

def kv_arr_str(k, vals): kvs.append(s(k) + struct.pack('<IIQ', 9, 8, len(vals)) + b''.join(s(x) for x in vals))
def b2u():
    bs = list(range(33,127)) + list(range(161,173)) + list(range(174,256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))
if os.environ.get('TOK'):
    m_ = b2u()
    toks = ['<unk>', '<s>', '</s>', '[INST]', '[/INST]', '[SYSTEM_PROMPT]', '[/SYSTEM_PROMPT]'] + [m_[b] for b in range(256)]
    toks += ['<fill%d>' % i for i in range(V - len(toks))]
    kv_str('tokenizer.ggml.model', 'gpt2'); kv_str('tokenizer.ggml.pre', 'tekken-num3')
    kv_arr_str('tokenizer.ggml.tokens', toks)
    kv_arr_i32('tokenizer.ggml.token_type', [3]*7 + [1]*(V-7))
    kv_arr_str('tokenizer.ggml.merges', [])
    kv_u32('tokenizer.ggml.bos_token_id', 1); kv_u32('tokenizer.ggml.eos_token_id', 2)
    kv_u32('tokenizer.ggml.add_bos_token', 1)
infos, blobs, off = [], [], 0
deq = {}
for name, arr in W.items():
    if quantized(name):
        raw, d = (mxfp4_pack if kind == 'mxfp4' else q8_pack)(arr)
        typ = 39 if kind == 'mxfp4' else 8
        data = raw.tobytes()
        deq[name] = d
    else:
        typ = 0
        data = np.ascontiguousarray(arr, dtype='<f4').tobytes()
        deq[name] = arr
    dims = list(reversed(arr.shape))
    infos.append(s(name) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) +
                 struct.pack('<IQ', typ, off))
    pad = (-len(data)) % 32
    blobs.append(data + b'\0' * pad)
    off += len(data) + pad

head = b'GGUF' + struct.pack('<IQQ', 3, len(infos), len(kvs)) + b''.join(kvs) + b''.join(infos)
head += b'\0' * ((-len(head)) % 32)
with open(out, 'wb') as f:
    f.write(head)
    for b in blobs: f.write(b)
np.savez(os.path.join(here, 'weights.npz'), **{k.replace('.', '__'): v for k, v in deq.items()})
print('wrote', out, kind, len(infos), 'tensors')
