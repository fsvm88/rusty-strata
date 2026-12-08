import csv,collections,re,sys
rows=[]
with open(sys.argv[1]) as fh:
    for x in csv.DictReader(fh):
        rows.append((int(x['Start_Timestamp']),int(x['End_Timestamp']),re.sub(r'\(.*','',x['Kernel_Name'])))
rows.sort()
epi=[i for i,r in enumerate(rows) if 'k_gdn_delta_rows_regs<false, true>' in r[2]]
# decode tokens: 30 epi launches each; take the last rep's decode: the last run of epi launches without a prefill between
# find the last big gap in epi indices (prefill in between = many kernels)
runs=[];cur=[epi[0]]
for a,b in zip(epi,epi[1:]):
    if b-a>400: runs.append(cur);cur=[]
    cur.append(b)
runs.append(cur)
print('epi runs',[len(r) for r in runs])
run=runs[-1]
# skip first 20 tokens of the run, use the rest
start=run[30*20]; end=run[-1]
seg=rows[start:end]
ntok=(len([i for i in run if start<=i<end]))/30
span=(seg[-1][1]-seg[0][0])/1e6
busy=sum(e-s for s,e,_ in seg)/1e6
print(f"tokens {ntok:.1f} span {span/ntok:.2f} ms/token busy {busy/ntok:.2f} ms/token launches {len(seg)/ntok:.0f}/token")
tot=collections.Counter();cnt=collections.Counter()
for s,e,n in seg: tot[n[:70]]+=e-s;cnt[n[:70]]+=1
for k,v in tot.most_common(int(sys.argv[2]) if len(sys.argv)>2 else 25):
    print(f"{v/1e3/ntok:8.3f} ms/tok {cnt[k]/ntok:6.1f} x {v/cnt[k]/1e3:7.1f} us  {k}")
gaps=[seg[i+1][0]-seg[i][1] for i in range(len(seg)-1)]
gaps.sort()
print('gap median us',gaps[len(gaps)//2]/1e3,'sum ms/token',sum(g for g in gaps if g>0)/1e6/ntok)
