"""Write a small synthetic Qwen3 GGUF for test_dense.pas."""
import struct,random,sys
from pathlib import Path
out=Path(sys.argv[1])
rng=random.Random(111)
def pack(fmt,*args): return struct.pack('<'+fmt,*args)
def string(s): return pack('Q',len(s))+s.encode()
def align(data): return data+b'\0'*(-len(data)%32)
hd=128
d=128
f=640 if "--wide" in sys.argv else 256
nq=2*hd
nk=hd
cfg={'embedding_length':d,'block_count':2,'feed_forward_length':f,'attention.head_count':2,
     'attention.head_count_kv':1,'attention.key_length':hd,'context_length':4096}
meta=string('general.architecture')+pack('I',8)+string('pascallm')
for k,v in cfg.items(): meta+=string('pascallm.'+k)+pack('II',4,v)
desc=[]
data=bytearray()
def tensor(name,c,r=0):
    if not r:
        b=pack('f',1.0)*c
        kind=0
    elif '--q8' in sys.argv:
        b=b''.join(pack('e',0.00045)+rng.randbytes(32) for _ in range(c*r//32))
        kind=8
    else:
        b=b''.join(pack('e',rng.uniform(-0.06,0.06)) for _ in range(c*r))
        kind=1
    dims=[c,r] if r else [c]
    desc.append(string(name+'.weight')+pack('I',len(dims))+pack('Q'*len(dims),*dims)+pack('IQ',kind,len(data)))
    data.extend(align(b))
tensor('token_embd',d,256)
tensor('output_norm',d)
for i in range(2):
    for k,c,r in [('attn_norm',d,0),('ffn_norm',d,0),('attn_q_norm',hd,0),('attn_k_norm',hd,0),
                  ('attn_q',d,nq),('attn_k',d,nk),('attn_v',d,nk),('attn_output',nq,d),
                  ('ffn_gate',d,f),('ffn_up',d,f),('ffn_down',f,d)]:
        tensor(f'blk.{i}.'+k,c,r)
with out.open('xb') as handle:
    handle.write(align(b'GGUF'+pack('IQQ',3,len(desc),len(cfg)+1)+meta+b''.join(desc)))
    handle.write(data)
