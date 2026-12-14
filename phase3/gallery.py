"""Make remote image previews, then build the offline comparison page from verified rows."""
import argparse,csv,hashlib,json
from pathlib import Path
from PIL import Image,ImageOps
from phase3.data import jobs

ROOT=Path("results/phase3/test")
RUN=Path("runs/phase3/test")
ARMS=json.loads(Path("configs/phase3_all.json").read_bytes())["arms"]

def previews(partial):
    import cv2,numpy as np
    from scripts.edges import edges
    cv2.setNumThreads(1)
    for case,seed in jobs("test",2):
        c=case["id"]
        path=ROOT/"thumbs"/c
        path.mkdir(parents=True,exist_ok=True)
        edge=path/"control.png"
        if not edge.exists():
            with Image.open(case["image"]) as im:
                rgb=ImageOps.fit(im.convert("RGB"),(1024,1024),Image.Resampling.LANCZOS)
            Image.fromarray(edges(np.asarray(rgb))).resize((640,640),Image.Resampling.LANCZOS).save(edge)
        for arm in ARMS:
            src=RUN/c/str(seed)/arm
            out=path/f"{seed}_{arm}.jpg"
            if partial and not src.with_suffix(".json").exists(): continue
            meta=json.loads(src.with_suffix(".json").read_bytes())
            if out.exists() and out.stat().st_mtime_ns>src.with_suffix(".json").stat().st_mtime_ns: continue
            with Image.open(src.with_suffix(".png")) as im:
                assert hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()==meta["image_hash"]
                im.resize((640,640),Image.Resampling.LANCZOS).save(out,quality=94,subsampling=0)
        print(c,seed,flush=True)

def page():
    def rows(name):
        with (ROOT/(name+".csv")).open() as f: return list(csv.DictReader(f))
    score={(r["id"],int(r["seed"]),r["arm"]):r for r in rows("rows")}
    assert len(score)==576
    data={}
    metrics=("net_512","siglip","net_f1")
    for c,s in jobs("test",2):
        ident=c["id"]
        path=ROOT/"thumbs"/ident
        entry=data.setdefault(ident,dict(id=ident,prompt=c["prompt"],seeds=[]))
        expected=[path/"control.png"]+[path/f"{s}_{a}.jpg" for a in ARMS]
        for p in expected:
            with Image.open(p) as im:
                assert im.size==(640,640)
                im.verify()
        entry["seeds"].append(dict(seed=s,m={a:[float(score[ident,s,a][k]) for k in metrics] for a in ARMS}))
    summary={r["arm"]:[float(r[k]) for k in metrics] for r in rows("means")}
    decision=json.loads((ROOT/"decision.json").read_bytes())
    payload=dict(items=list(data.values()),summary=summary,arms=ARMS,metrics=metrics,decision=decision)
    template=Path("phase3/gallery.html").read_text()
    (ROOT/"index.html").write_text(template.replace("__DATA__",json.dumps(payload,ensure_ascii=False).replace("<",r"\u003c")))
    print(len(data),"photos,",len(score),"images")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["previews","partial","page"])
    a=p.parse_args().action
    if a=="page": page()
    else: previews(a=="partial")

