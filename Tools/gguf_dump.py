"""Print what the engine needs to know about a GGUF file, without third-party packages.

    python gguf_dump.py model.gguf > dump.txt

Paste dump.txt back. For a split model give the first part (…-00001-of-0000N.gguf).
Prints: every metadata key (long arrays shortened), the chat template, the special tokens,
the tensor types, and the shapes of the tensors of blocks 0 to 3 (the pattern shows there).
"""
import struct, sys, collections

T = {0: ('<B', 1), 1: ('<b', 1), 2: ('<H', 2), 3: ('<h', 2), 4: ('<I', 4), 5: ('<i', 4),
     6: ('<f', 4), 7: ('<?', 1), 10: ('<Q', 8), 11: ('<q', 8), 12: ('<d', 8)}
QN = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K',
      12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S',
      20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64',
      28: 'F64', 29: 'IQ1_M', 30: 'BF16', 39: 'MXFP4', 43: 'FP8'}

f = open(sys.argv[1], 'rb')
def rd(fmt):
    n = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(n))[0]
def rstr():
    n = rd('<Q'); return f.read(n).decode('utf-8', 'replace')
def rval(t):
    if t == 8: return rstr()
    if t == 9:
        et = rd('<I'); n = rd('<Q')
        if et == 8: return [rstr() for _ in range(n)]
        fmt, sz = T[et]
        raw = f.read(sz * n)
        return list(struct.unpack('<%d%s' % (n, fmt[1]), raw))
    fmt, sz = T[t]
    return rd(fmt)

assert f.read(4) == b'GGUF'
ver = rd('<I'); nt = rd('<Q'); nk = rd('<Q')
print('GGUF version', ver, 'tensors', nt, 'keys', nk)
kv = collections.OrderedDict()
for _ in range(nk):
    k = rstr(); t = rd('<I'); kv[k] = rval(t)

print('\n== metadata')
for k, v in kv.items():
    if k == 'tokenizer.chat_template': continue
    if isinstance(v, list) and len(v) > 24:
        extra = ''
        if k.endswith('.tokens'): extra = ' first=%r' % (v[:6],)
        print('%s = [%d items]%s %s' % (k, len(v), extra, '' if isinstance(v[0], str) else repr(v[:12]) + ' ...'))
    else:
        print('%s = %r' % (k, v))

print('\n== special tokens')
toks = kv.get('tokenizer.ggml.tokens', [])
types = kv.get('tokenizer.ggml.token_type', [])
for i, t in enumerate(toks):
    if i < len(types) and types[i] in (3, 4):
        print(i, repr(t), 'type', types[i])
    if i > 3000: break

print('\n== chat template')
print(kv.get('tokenizer.chat_template', '(none)'))

print('\n== tensors')
tens = []
for _ in range(nt):
    name = rstr(); nd = rd('<I'); dims = [rd('<Q') for _ in range(nd)]; typ = rd('<I'); off = rd('<Q')
    tens.append((name, dims, typ))
cnt = collections.Counter(QN.get(t[2], str(t[2])) for t in tens)
print('types:', dict(cnt))
for name, dims, typ in tens:
    if not name.startswith('blk.') or name.split('.')[1] in ('0', '1', '2', '3', '4'):
        print('%-44s %-8s %s' % (name, QN.get(typ, typ), dims))
