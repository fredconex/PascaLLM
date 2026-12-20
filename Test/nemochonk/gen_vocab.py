import struct, sys
def s(x):
    b = x.encode(); return struct.pack('<Q', len(b)) + b
def bytes_to_unicode():
    bs = list(range(33,127)) + list(range(161,173)) + list(range(174,256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))
m = bytes_to_unicode()
tokens = ['<unk>', '<s>', '</s>', '[INST]', '[/INST]'] + [m[b] for b in range(256)]
types = [3,3,3,3,3] + [1]*256
kvs = []
kvs.append(s('general.architecture') + struct.pack('<I', 8) + s('nemochonk'))
kvs.append(s('tokenizer.ggml.model') + struct.pack('<I', 8) + s('gpt2'))
kvs.append(s('tokenizer.ggml.pre') + struct.pack('<I', 8) + s(sys.argv[2]))
kvs.append(s('tokenizer.ggml.tokens') + struct.pack('<IIQ', 9, 8, len(tokens)) + b''.join(s(t) for t in tokens))
kvs.append(s('tokenizer.ggml.token_type') + struct.pack('<IIQ', 9, 5, len(types)) + b''.join(struct.pack('<i', t) for t in types))
kvs.append(s('tokenizer.ggml.merges') + struct.pack('<IIQ', 9, 8, 0))
kvs.append(s('tokenizer.ggml.bos_token_id') + struct.pack('<II', 4, 1))
kvs.append(s('tokenizer.ggml.eos_token_id') + struct.pack('<II', 4, 2))
kvs.append(s('tokenizer.ggml.add_bos_token') + struct.pack('<IB', 7, 1))
head = b'GGUF' + struct.pack('<IQQ', 3, 0, len(kvs)) + b''.join(kvs)
open(sys.argv[1], 'wb').write(head)
