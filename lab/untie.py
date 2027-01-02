#!/usr/bin/env python3
"""Copy a GGUF file with a Q4_K word table and store the table a second time, as the output matrix.

    python3 lab/untie.py IN.gguf OUT.gguf

The model computes the same. Lithium can then leave the first copy in the file, which the small test model does not allow.
"""
import struct,sys
src,dst=sys.argv[1:]; f=open(src,'rb')
raw=b''
def rd(s):
    global raw; b=f.read(struct.calcsize('<'+s)); raw+=b; return struct.unpack('<'+s,b)
def st():
    global raw; n=rd('Q')[0]; b=f.read(n); raw+=b; return b
F={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}; kv={}
def val(t):
    if t==8: return st()
    if t==9:
        e,n=rd('IQ'); return [val(e) for _ in range(n)]
    return rd(F[t])[0]
f.read(4); v,nt,nk=struct.unpack('<IQQ',f.read(20))
for _ in range(nk): k=st(); kv[k]=val(rd('I')[0])
al=kv.get(b'general.alignment',32); raw_kv=raw; raw=b''; T=[]
for _ in range(nt): n=st(); d=rd('I')[0]; s=rd('Q'*d); t,o=rd('IQ'); T.append((n,s,t,o))
pad=lambda x:(x+al-1)//al*al
base=pad(f.tell()); f.seek(0,2); data=f.tell()-base
assert not any(t[0]==b'output.weight' for t in T)
n,s,t,o=next(x for x in T if x[0]==b'token_embd.weight'); assert t==14
size=s[0]*s[1]//256*210; end=pad(data)
with open(dst,'wb') as w:
    w.write(b'GGUF'+struct.pack('<IQQ',v,nt+1,nk)+raw_kv+raw)
    w.write(struct.pack('<Q',13)+b'output.weight'+struct.pack('<I',2)+struct.pack('<QQ',*s)+struct.pack('<IQ',t,end))
    w.write(b'\0'*(pad(w.tell())-w.tell())); f.seek(base)
    while b:=f.read(1<<24): w.write(b)
    w.write(b'\0'*(end-data)); f.seek(base+o); w.write(f.read(size))
