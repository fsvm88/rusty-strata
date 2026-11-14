import struct, sys, collections, glob
NAMES={0:'F32',1:'F16',8:'Q8_0',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',29:'IQ1_M',30:'BF16',42:'Q2_0'}
def parse(path):
    f=open(path,'rb'); 
    def rd(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize(fmt)))[0]
    def rs(): n=rd('Q'); return f.read(n).decode('utf-8','replace')
    SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    def skipv(t):
        if t==8: rs()
        elif t==9:
            et=rd('I'); n=rd('Q')
            for _ in range(n): skipv(et)
        else: f.seek(SZ[t],1)
    assert f.read(4)==b'GGUF'; ver=rd('I'); nt=rd('Q'); nkv=rd('Q')
    align=32; kv={}
    for _ in range(nkv):
        k=rs(); t=rd('I')
        if k=='general.alignment': align=rd('I')
        elif k in('split.no','split.count','split.tensors.count'): kv[k]=rd({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',10:'Q',11:'q'}[t])
        else: skipv(t)
    ts=[]
    for _ in range(nt):
        n=rs(); nd=rd('I'); d=[rd('Q') for _ in range(nd)]; ty=rd('I'); off=rd('Q'); ts.append((n,d,ty,off))
    pos=f.tell(); data_start=(pos+align-1)//align*align
    return ver,align,kv,ts,data_start
import os

import sys
# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (1 <= len(sys.argv) - 1 <= 1):
    sys.exit("usage: census.py <gguf-glob>")
for p in sorted(glob.glob(sys.argv[1])):
    ver,al,kv,ts,ds=parse(p); size=os.path.getsize(p)
    c=collections.Counter(t[2] for t in ts)
    print(os.path.basename(p),'v',ver,'align',al,kv,'tensors',len(ts),'data_start',ds,'filesize',size)
    print('  census',{NAMES.get(k,k):v for k,v in sorted(c.items())})
    # bytes by consecutive offsets
    offs=sorted((t[3],t[0],t[2]) for t in ts)
    by=collections.Counter()
    for i,(o,n,ty) in enumerate(offs):
        end=offs[i+1][0] if i+1<len(offs) else size-ds
        by[ty]+=end-o
    print('  bytes(incl padding)',{NAMES.get(k,k):round(v/2**30,2) for k,v in by.items()})
    # expert tensors types
    ex=collections.Counter((t[0].split('.')[-2] if 'exps' in t[0] else None,t[2]) for t in ts if 'exps' in t[0])
    print('  experts',{(a,NAMES.get(b,b)):v for (a,b),v in sorted(ex.items())})
