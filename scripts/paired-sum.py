import sys,statistics as st,collections
rows=[l.split('\t') for l in open(sys.argv[1]).read().strip().split('\n')]
d=collections.defaultdict(dict)
for n,c,v in rows: d[n][int(c)]=float(v)
base=sys.argv[2] if len(sys.argv)>2 else 'off'
cycles=sorted(d[base])
print(f"{'cond':8s} {'mean':>7s} {'median':>7s}  paired diff vs {base}: mean%  se%  n")
for n in d:
    vals=[d[n][c] for c in cycles if c in d[n]]
    diffs=[(d[n][c]/d[base][c]-1)*100 for c in cycles if c in d[n]]
    se=st.stdev(diffs)/len(diffs)**.5 if len(diffs)>1 else 0
    print(f"{n:8s} {st.mean(vals):7.2f} {st.median(vals):7.2f}   {st.mean(diffs):+6.2f}  {se:5.2f}  {len(diffs)}")
