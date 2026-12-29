from pathlib import Path
import csv,sys,numpy as np
root=Path(sys.argv[1])
rows=[]
for p in sorted(root.glob("*_clips.csv")):
    def read(path):
        with path.open() as h: return list(csv.DictReader(h))
    a=read(p)
    b=read(root/"four"/p.name)
    assert len(a)==len(b)==151 and [r["input_sha256"] for r in a]==[r["input_sha256"] for r in b]
    y=np.array([float(r["gt"]) for r in a])
    for k in ["fp32","int8"]:
        x,z=[np.array([float(r[k]) for r in t]) for t in (a,b)]
        err=np.abs(np.round(x)-y)
        rows.append([p.stem[:-6],k,np.mean(err==0),np.mean(err<=1),np.mean(err>=3),np.mean(np.abs(x-z)),np.max(np.abs(x-z)),np.sum(np.round(x)!=np.round(z)),np.sum((err<=1)!=(np.abs(np.round(z)-y)<=1))])
with (root/"clip_summary.csv").open("w",newline="") as h:
    w=csv.writer(h)
    w.writerow("run mode exact_default obo_default error_ge3_default mean_abs_thread_change max_abs_thread_change rounded_flips obo_flips".split())
    w.writerows(rows)
for tag in ["Direct","Unweighted_KD","Weighted_Periodic_KD"]:
    for k in ["fp32","int8"]:
        g=[r[2:] for r in rows if r[0].startswith(tag) and r[1]==k]
        if g: print(tag,k,len(g),np.round(np.mean(g,axis=0)[:3],5),"flips",np.sum(g,axis=0)[-2:])
