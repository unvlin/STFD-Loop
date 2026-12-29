import json, hashlib, sys, csv, statistics as st, math
from pathlib import Path
base=Path(sys.argv[1])
out=Path(sys.argv[2])
seeds=[42,102,202]
T=["Full_L4","STFDLoop_L1","NoMotion_L4","Unshared_NoStep_L3"]
S=["Direct","Unweighted_KD","Weighted_Periodic_KD"]
rows=[]
paired=[]
for variants,folder,metrics in [(T,base,"single_MAE single_OBO tta_MAE tta_OBO"),(S,base/"students_20261229","FP32_MAE FP32_OBO INT8_MAE INT8_OBO E_N_cont Signed_Bias")]:
    data={}
    for v in variants:
        data[v]=[]
        for s in seeds:
            p=folder/f"{v}_s{s}.json"
            if not p.exists(): continue
            r=json.loads(p.read_text())
            assert r["seed"]==s and r.get("regime",r.get("variant"))==v
            if v in S[1:]:
                ck=base/"clean_retrain"/f"CleanTeacher_Full_L4_s{s}.pt"
                assert r["teacher_sha256"]==hashlib.sha256(ck.read_bytes()).hexdigest()
            data[v].append(r)
        print(v,len(data[v]),*[round(st.mean(r[k] for r in data[v]),5) for k in metrics.split()] if data[v] else [])
        for k in metrics.split():
            x=[r[k] for r in data[v]]
            if len(x)==3: rows.append([v,k,*x,st.mean(x),st.stdev(x)])
    pairs=[(T[0],v) for v in T[1:]] if variants==T else [(S[2],S[1]),(S[2],S[0]),(S[1],S[0])]
    for a,b in pairs:
        if min(len(data[a]),len(data[b]))<3: continue
        for k in metrics.split():
            d=[i[k]-j[k] for i,j in zip(data[a],data[b])]
            m=st.mean(d)
            h=4.30265273*st.stdev(d)/math.sqrt(3)
            paired.append([a,b,k,*d,m,m-h,m+h])
for name,header,items in [("means.csv","model metric s42 s102 s202 mean sd",rows),("pairs.csv","A B metric delta42 delta102 delta202 mean_A_minus_B low95_t high95_t",paired)]:
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(items)
