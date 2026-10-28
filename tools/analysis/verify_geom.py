import sys, glob, os
sys.argv=[sys.argv[0],'x']
exec(open(os.path.dirname(os.path.abspath(__file__))+'/census.py').read().split('import os\nfor p')[0])
GEOM={0:(1,4),1:(1,2),8:(32,34),14:(256,210),16:(256,66),20:(32,18),21:(256,110),22:(256,82),23:(256,136),29:(256,56),30:(1,2),42:(64,18)}
bad=0;n=0;tot=0
for p in sorted(glob.glob('/var/lib/strata/Strata-data/models/swift-IQ2_XS/*.gguf')+['/var/lib/strata/Strata-data/mtp/mtp-q2_0.gguf']):
    ver,al,kv,ts,ds=parse(p); size=os.path.getsize(p)
    offs=sorted((t[3],t) for t in ts)
    for i,(o,t) in enumerate(offs):
        end=offs[i+1][0] if i+1<len(offs) else size-ds
        el=1
        for x in t[1]: el*=x
        be,bb=GEOM[t[2]]
        assert t[1][0]%be==0,(t[0],t[1],t[2])
        need=el//be*bb; pad=(need+al-1)//al*al
        n+=1; tot+=need
        if end-o!=pad: bad+=1; print('MISMATCH',t[0],t[2],end-o,need,pad)
        if o%al: print('UNALIGNED',t[0])
print('tensors checked',n,'mismatches',bad,'payload GiB',round(tot/2**30,2))
