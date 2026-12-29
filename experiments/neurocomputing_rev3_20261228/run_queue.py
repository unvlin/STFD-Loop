import sys,json,pathlib,torch
import teacher_fixed as t
for seed in (42,102,202):
    for v in sys.argv[1:]:
        p=pathlib.Path(t.OUT_DIR)/f"{v}_s{seed}.json"
        ckpt=pathlib.Path(t.OUT_DIR)/"clean_retrain"/f"CleanTeacher_{v}_s{seed}.pt"
        assert not p.exists() and not ckpt.exists(), p
        r=t.train_teacher_clean(v,torch.device("cuda:0"),seed=seed,epochs=120)
        p.write_text(json.dumps(r,indent=2))
        torch.cuda.empty_cache()
