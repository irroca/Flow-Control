"""Audit and recompute the registered comparison without model weights or remote images."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from phase3.aggregate import aggregate,expected_jobs,HASHES
from phase3.core import digest, OUT, write_json
from phase3.data import jobs
from phase3.references import LOCK,identity
from scripts.summarize import save

def read(p): return json.loads(p.read_bytes())

def table(p):
    with p.open(encoding="utf8",newline="") as f: return list(csv.DictReader(f))

def check_training(lock):
    cfg=read(Path("configs/phase3_train.json"))
    expected={s:[(c["id"],seed) for c,seed in jobs(s)] for s in ("train","val")}
    summary=[]
    for arm,(kind,target) in cfg["arms"].items():
        p=OUT/"train"/arm
        m=read(p.with_suffix(".json"))
        assert m["config"]==cfg and m["target"]==target and m["kind"]==kind and m["arm"]==arm
        assert m["train_file_sha256"]==digest("phase3/train.py")
        assert m["version"]==lock["inference"]["version"]
        assert digest(p.with_suffix(".safetensors"))==m["weights_sha256"]
        assert {s:[(c["id"],c["seed"]) for c in rows] for s,rows in m["sources"].items()}==expected
        best=min(m["history"],key=lambda r:r["val_mse"])
        assert best["step"]==m["best_step"]
        np.testing.assert_allclose(best["val_mse"]/m["history"][0]["val_mse"],m["val_mse_fraction"])
        summary.append(dict(arm=arm,target=target,params=m["parameters"],best_step=m["best_step"],
                 train_mse=best["train_mse"],val_mse=best["val_mse"],val_reduction=1-m["val_mse_fraction"],
                 fit_seconds=m["fit_seconds"],peak_gib=m["peak_gib"]))
    save(OUT/"train/summary.csv",summary)

def check_speed(folder,lock):
    env=read(folder/"environment.json")
    assert env["status"]=="complete" and env["args"]["rounds"]==7 and not env["args"]["shared"]
    assert env["version"]==lock["inference"]["version"]
    assert env["bench_sha256"]==digest("phase3/bench.py") and env["learner_sha256"]==digest("phase3/learner.py")
    assert all(digest(folder/k)==v for k,v in env["files"].items())
    c,s=next(jobs("val"))
    v=read(OUT/"val/trace"/f'{c["id"]}_{s}.json')
    assert env["case"]==c["id"] and env["seed"]==s and all(env[k]==v[k] for k in HASHES)
    for a in ("hold","split","linear","conv"):
        assert env["warmup"][a]["image_hash"]==v["outputs"][a]["image_hash"]
    for a in ("linear","conv"):
        for field,ext in (("weights_sha256","safetensors"),("checkpoint_metadata_sha256","json")):
            assert env["heads"][a][field]==lock["inference"]["code"][a+"."+ext]
    raw=table(folder/"raw.csv")
    names={"hold","split","linear","conv","full"}
    assert len(raw)==35 and {(int(r["round"]),r["arm"]) for r in raw}=={(i,a) for i in range(1,8) for a in names}
    for r in raw:
        a=r["arm"]
        assert r["image_hash"]==env["warmup"][a]["image_hash"] and int(r["n_dit"])==6
        assert int(r["n_control"])==(6 if a=="full" else 2)
        assert r["clients_before"]==r["clients_after"]=="1"
    times={a:float(np.median([float(r["seconds"]) for r in raw if r["arm"]==a])) for a in sorted(names)}
    np.testing.assert_allclose([times[r["arm"]] for r in table(folder/"summary.csv")],
                               [float(r["median"]) for r in table(folder/"summary.csv")])
    ratio=times["conv"]/times["split"]
    micro=table(folder/"heads.csv")
    assert len(micro)==30 and all(r["clients_before"]==r["clients_after"]=="1" for r in micro)
    return dict(source=str(folder),seconds=times,pass_latency=ratio<=1.05,ratio_to_split=ratio,
               saving_vs_full=1-times["conv"]/times["full"],matched_val_arms=4,
               head_ms={a:float(np.median([float(r["ms_per_call"]) for r in micro if r["arm"]==a]))
                        for a in ("linear","conv")})

def audit_blocks(plan,rows,lock):
    root=OUT/plan["name"]
    scores={(r["id"],int(r["seed"]),r["arm"]):r for r in rows}
    traces=[]
    expected=expected_jobs(plan)
    for name in ("trace","refs"):
        assert {p.name for p in (root/name).glob("*.json")}=={f"{c}_{s}.json" for c,s in expected}
    for c,s in expected:
        a,b=[read(root/name/f"{c}_{s}.json") for name in ("trace","refs")]
        assert a["tag"]==lock["inference"] and b["lock"]==digest(LOCK)
        assert set(a["outputs"])==set(lock["inference"]["plan"]["arms"]) and set(b["outputs"])=={"full","full30"}
        assert a["id"]==b["id"]==c and a["seed"]==b["seed"]==s
        for arm,rec in {**a["outputs"],**b["outputs"]}.items():
            row=scores[c,s,arm]
            assert all(a[k]==b[k]==row[k] for k in HASHES)
            assert row["image_hash"]==rec["image_hash"]
            count={"full":(6,6),"full30":(30,30),"held4":(9,2)}.get(arm,(6,2))
            assert (int(row["n_dit"]),int(row["n_control"]))==count
        m={k:v["velocity_mse"] for k,v in a["outputs"].items()}
        assert m.pop("split") is None and m.pop("held4")==0 and all(0<=x<float("inf") for x in m.values())
        traces.append(dict(id=c,seed=s,**m))
    for k in HASHES[:2]: assert len({scores[c,s,"conv"][k] for c,s in expected})==64
    for k in HASHES[2:]: assert len({scores[c,s,"conv"][k] for c,s in expected})==32
    save(root/"velocity.csv",traces)
    errors={k:float(np.mean([t[k] for t in traces])) for k in m}
    return {k:dict(mse=v,reduction=1-v/errors["hold"],wins_in_64=sum(t[k]<t["hold"] for t in traces))
            for k,v in errors.items()}

def decide(rows,paired,photos):
    metrics=("net_512","siglip","net_f1")
    main={r["metric"]:r for r in paired if (r["arm_a"],r["arm_b"])==("conv","split")}
    assert set(main)==set(metrics)
    ids=[r["id"] for r in photos if r["arm"]=="conv"]
    assert len(ids)==len(set(ids))==32
    by_id={(r["id"],r["arm"]):r for r in photos}
    diffs=np.asarray([[by_id[c,"conv"][k]-by_id[c,"split"][k] for k in metrics] for c in ids])
    np.testing.assert_allclose(diffs.mean(axis=0),[main[k]["delta"] for k in metrics])
    by_seed={(r["id"],int(r["seed"]),r["arm"]):r for r in rows}
    repeats=[]
    for rep in range(2):
        pairs=list(jobs("test",2))[rep::2]
        delta=np.asarray([[float(by_seed[c["id"],s,"conv"][k])-float(by_seed[c["id"],s,"split"][k])
                         for k in metrics] for c,s in pairs])
        repeats.append(dict(replica=rep,delta=dict(zip(metrics,delta.mean(axis=0))),
                           wins=dict(zip(metrics,(delta>0).sum(axis=0).tolist()))))
    order=np.argsort(diffs[:,0],kind="stable")
    selected=[ids[order[i]] for i in (0,15,31)]
    x,y=diffs[:,0]>0,diffs[:,1]>0
    leave_one=(diffs.sum(axis=0)-diffs)/(len(diffs)-1)
    passed=main["net_512"]["low"]>0 and main["siglip"]["low"]>-.005
    return dict(primary=main,structure_and_text_preserved=bool(passed),text_improved=bool(main["siglip"]["low"]>0),
           joint=dict(both=int(sum(x&y)),structure_only=int(sum(x&~y)),text_only=int(sum(~x&y)),neither=int(sum(~x&~y))),
           leave_one_range={k:[v.min(),v.max()] for k,v in zip(metrics,leave_one.T)},
           by_replica=repeats,selected=selected)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bench",default="clean")
    p.add_argument("--quality-only",action="store_true")
    args=p.parse_args()
    lock=read(LOCK)
    assert __debug__ and identity()==lock
    check_training(lock)
    for name in ("dev","val","all"):
        plan=read(Path("configs/phase3_"+name+".json"))
        folder=OUT/plan["name"]
        rows=table(folder/"rows.csv")
        means,paired,photos=aggregate(rows,plan)
        assert len(list((folder/"sheets").glob("*.jpg")))==len(expected_jobs(plan))
        for filename,data in (("means",means),("paired",paired),("per_image",photos)):
            save(folder/(filename+".csv"),data)
    assert plan==lock["score"] and len(rows)==576
    d=decide(rows,paired,photos)
    d.update(lock=digest(LOCK),verified_rows=len(rows),teacher_velocity=audit_blocks(plan,rows,lock))
    if not args.quality_only: d["speed"]=check_speed(OUT/"bench"/args.bench,lock)
    write_json(folder/("quality.json" if args.quality_only else "decision.json"),d)
    print(json.dumps(d,indent=2))

if __name__=="__main__": main()

