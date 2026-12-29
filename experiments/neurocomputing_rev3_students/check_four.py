from scripts.exp_optionA_real_ort_6cell_and_calib import load_csv_samples,resample_sequence,build_motion_features,compute_mae_obo
from pathlib import Path
import sys,json,time,hashlib,csv
import numpy as np
import onnxruntime as ort
src,out=map(Path,sys.argv[1:])
te=load_csv_samples("data/skeletons/test.csv","data/skeletons/test","repcount")
y=np.array([float(t["gt_count"]) for t in te])
assert len(te)==151
xs=[build_motion_features(resample_sequence(t["kpts"],t["density"],256)[0])[None].astype(np.float32) for t in te]
ids=[hashlib.sha256(x.tobytes()).hexdigest() for x in xs]
o=ort.SessionOptions()
o.intra_op_num_threads=4
o.inter_op_num_threads=1
done=set()
for poll in range(150):
    for p in sorted(src.glob("*_s*.json")):
        if p in done: continue
        r=json.loads(p.read_text())
        preds=[]
        for mode,ext in [("FP32","_fp32.onnx"),("INT8","_qdq_int8.onnx")]:
            f=src/"onnx"/(p.stem+ext)
            sess=ort.InferenceSession(str(f),o,providers=["CPUExecutionProvider"])
            key=sess.get_inputs()[0].name
            a=np.array([sess.run(None,{key:x})[0].astype(np.float64).sum() for x in xs])
            m=compute_mae_obo(a,y)
            print(p.stem,mode,m,"Exact",np.mean(np.round(a)==y),f.stat().st_size,flush=True)
            if not all(abs(m[k]-r[mode+"_"+k])<0.00011 for k in ["MAE","OBO"]): print("MISMATCH",p.stem,mode)
            preds.append(a)
        drift=float(np.mean(abs(preds[0]-preds[1]))); print("DRIFT",p.stem,drift,r["E_N_cont"],"OK" if abs(drift-r["E_N_cont"])<0.00011 else "MISMATCH")
        with (out/(p.stem+"_clips.csv")).open("w",newline="") as h:
            w=csv.writer(h)
            w.writerow(["test_index","input_sha256","gt","fp32","int8"])
            w.writerows(zip(range(len(te)),ids,y,*preds))
        done.add(p)
    if len(done)==9: break
    time.sleep(15)
print("AUDITED",len(done))
