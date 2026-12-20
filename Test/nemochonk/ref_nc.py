"""Straight numpy transcription of llama.cpp's nemochonk graph (float64, padded 128x128 delta-net state)."""
import sys, numpy as np
W = {k.replace('__', '.'): v.astype(np.float64) for k, v in np.load(sys.argv[1]).items()}
toks = [5, 17, 99, 3, 250, 42, 7, 7, 120, 61, 8, 199, 33, 1]
import os
DIM, H, HD, NH, IH, ID, NE, NU, LAT, FF = 128, 2, 64, 2, 2, 32, 6, 2, 64, 96
TOPK = int(os.environ.get("TOPK", "4"))
pattern = ['ME', 'M-', '*E', 'M']
EPS, LN = 1e-5, 1e-5
sig = lambda x: 1/(1+np.exp(-x))
def rms(x, w=None, eps=EPS):
    y = x / np.sqrt((x*x).mean(-1, keepdims=True) + eps)
    return y*w if w is not None else y
def ln(x, w, b):
    mu = x.mean(-1, keepdims=True); v = ((x-mu)**2).mean(-1, keepdims=True)
    return (x-mu)/np.sqrt(v+LN)*w + b
def act(x): 
    t = 16*np.tanh(x/16); return np.maximum(t, 0)**2
def l2(x, eps=1e-6):
    return x / np.maximum(np.sqrt((x*x).sum(-1, keepdims=True)), eps)

n = len(toks)
x = W['token_embd.weight'][toks]                      # [n, DIM]
streams = np.repeat(x[:, None, :], 3, axis=1)        # [n, 3, DIM]
def read(w, norm): return rms(np.einsum('s,tsd->td', w, streams), norm)
def write(mix, w, upd):
    global streams
    streams = np.einsum('ab,tbd->tad', mix, streams) + w[None, :, None]*upd[:, None, :]

def gdp(b, x):
    S_k = 128
    q = x @ W[b+'attn_q.weight'].T; k = x @ W[b+'attn_k.weight'].T; v = x @ W[b+'attn_v.weight'].T
    qkv = np.concatenate([q, k, v], axis=1)           # [n, C]
    C = qkv.shape[1]
    w = W[b+'ssm_conv1d.weight']                      # [C, 4]
    pad = np.concatenate([np.zeros((3, C)), qkv])
    conv = sum(pad[j:j+n]*w[:, j] for j in range(4))
    mixed = conv/(1+np.exp(-conv))
    qq = l2(mixed[:, :H*128].reshape(n, H, 128))
    kk = l2(mixed[:, H*128:H*128*4].reshape(n, 3, H, 128))
    vv = mixed[:, H*128*4:].reshape(n, 3, H, 64)
    beta = sig(x @ W[b+'ssm_beta.weight'].T).reshape(n, 3, H)
    g = np.log1p(np.exp(x @ W[b+'ssm_alpha.weight'].T + W[b+'ssm_dt.bias'])) * W[b+'ssm_a.weight']   # [n, H]
    state = np.zeros((H, S_k, S_k))                   # state[h, j, i], rows j >= 64 stay zero (padded value)
    outs = np.zeros((n, H, 64))
    for t in range(n):
        for h in range(H):
            for s in range(3):
                if s == 0: state[h] *= np.exp(g[t, h])
                kv = state[h] @ kk[t, s, h]
                vp = np.zeros(S_k); vp[:64] = vv[t, s, h]
                delta = (vp - kv)*beta[t, s, h]
                state[h] += np.outer(delta, kk[t, s, h])
            outs[t, h] = (state[h] @ qq[t, h])[:64] / np.sqrt(S_k)
    gate = x @ W[b+'attn_gate.weight'].T
    o = outs.reshape(n, -1) * (gate/(1+np.exp(-gate)))
    o = rms(o.reshape(n, H, 64)).reshape(n, -1) * W[b+'ssm_norm.weight']
    return o @ W[b+'attn_output.weight'].T

def mqa(b, x):
    q = (x @ W[b+'attn_q.weight'].T).reshape(n, NH, HD)
    k = x @ W[b+'attn_k.weight'].T; v = x @ W[b+'attn_v.weight'].T
    ik = ln(x @ W[b+'indexer.attn_k.weight'].T, W[b+'indexer.k_norm.weight'], W[b+'indexer.k_norm.bias'])
    iq = (ln(x, W[b+'indexer.q_norm.weight'], W[b+'indexer.q_norm.bias']) @ W[b+'indexer.attn_q_b.weight'].T).reshape(n, IH, ID)
    iw = (x @ W[b+'indexer.proj.weight'].T)/np.sqrt(ID*IH)
    out = np.zeros((n, NH*HD))
    for t in range(n):
        keys = np.arange(t+1)
        if t+1 > TOPK:
            sc = np.array([(iw[t]*np.maximum(iq[t] @ ik[s], 0)).sum() for s in keys])
            keys = keys[np.argsort(-sc)[:TOPK]]
        for h in range(NH):
            s = (q[t, h] @ k[keys].T)/np.sqrt(HD)
            p = np.exp(s-s.max()); p /= p.sum()
            out[t, h*HD:(h+1)*HD] = p @ v[keys]
    return out @ W[b+'attn_output.weight'].T

def moe(b, x, routed):
    logits = routed @ W[b+'ffn_gate_inp.weight'].T
    lat = routed @ W[b+'ffn_latent_down.weight'].T
    probs = sig(logits); sel = probs + W[b+'exp_probs_b.bias']
    acc = np.zeros((n, LAT))
    for t in range(n):
        ids = np.argsort(-sel[t])[:NU]
        w = probs[t, ids]; w = w/max(w.sum(), 6.103515625e-5)*2.5
        for e, we in zip(ids, w):
            hdn = act(W[b+'ffn_up_exps.weight'][e] @ lat[t])
            acc[t] += we*(W[b+'ffn_down_exps.weight'][e] @ hdn)
    acc = rms(acc, W[b+'ffn_routed_norm.weight'])
    shared = act(x @ W[b+'ffn_up_shexp.weight'].T) @ W[b+'ffn_down_shexp.weight'].T
    return shared + acc @ W[b+'ffn_latent_up.weight'].T

for i, p in enumerate(pattern):
    b = f'blk.{i}.'
    cur = read(W[b+'hc_attn_read.weight'], W[b+'attn_norm.weight'])
    short = read(W[b+'hc_moe_read.weight'], W[b+'ffn_pre_exp_norm.weight']) if b+'hc_moe_read.weight' in W else None
    upd = gdp(b, cur) if p[0] == 'M' else mqa(b, cur)
    write(W[b+'hc_attn_mix.weight'], W[b+'hc_attn_write.weight'], upd)
    if len(p) > 1:
        cur = read(W[b+'hc_ffn_read.weight'], W[b+'ffn_norm.weight'])
        upd = moe(b, cur, short) if p[1] == 'E' else act(cur @ W[b+'ffn_up.weight'].T) @ W[b+'ffn_down.weight'].T
        write(W[b+'hc_ffn_mix.weight'], W[b+'hc_ffn_write.weight'], upd)
last = rms(np.einsum('s,sd->d', W['hc_head_read.weight'], streams[-1]), W['output_norm.weight'])
logits = W['output.weight'] @ last
mine = np.fromfile(sys.argv[2], dtype=np.float32).astype(np.float64)
print('ref logits[0..3]', logits[:4])
print('max |diff|', np.abs(logits-mine).max(), ' max |ref|', np.abs(logits).max(), ' argmax ref/mine', logits.argmax(), mine.argmax())
print('relative rms err', np.sqrt(((logits-mine)**2).mean()/(logits**2).mean()))
