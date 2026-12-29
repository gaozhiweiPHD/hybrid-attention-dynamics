import csv,statistics as st
from pathlib import Path
models=[]
for name in ('transformerpp-2.7b','mamba2attn-2.7b'):
    rows=list(csv.DictReader(open(name+'.csv'))); depth=max(int(r['layer']) for r in rows)
    assert len(rows)==16*(depth+1)
    data={(int(r['passage']),int(r['layer'])):r for r in rows};models.append((depth,data));print(name)
    for layer in [0,depth//4,depth//2,3*depth//4,depth]:
        print(layer,*[round(st.median(float(data[i,layer][col]) for i in range(16)),5) for col in ('s2','ratio','cos')])
for frac in (.75,1):
    for col in ('s2','ratio'):
        changes=[];levels=[]
        for i in range(16):
            vals=[(float(data[i,round(d*frac)][col]),float(data[i,0][col])) for d,data in models];levels.append(vals[1][0]-vals[0][0]);changes.append((vals[1][0]-vals[1][1])-(vals[0][0]-vals[0][1]))
        print(frac,col,'level wins',sum(x>0 for x in levels),'change wins',sum(x>0 for x in changes),'median paired change',round(st.median(changes),5))