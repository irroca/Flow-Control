"""Prepare the next 200 eligible, disjoint COCO photos without scoring any output."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
from PIL import Image,ImageOps
from phase2 import prepare as src
from phase3 import prepare as prior

ROOT=Path("data/phase4")
def load(p):
    return json.loads(Path(p).read_bytes())

def inspect(row):
    raw=Path(row["image"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row["sha256"]
    rgb=src.pixel_hash(raw)
    assert rgb==row.get("rgb_sha256",rgb)
    with Image.open(BytesIO(raw)) as im:
        im=im.convert("RGB")
        def crop(k):
            return hashlib.sha256(ImageOps.fit(im,(k,k),Image.Resampling.LANCZOS).tobytes()).hexdigest()
        return dict(id=row["id"],rgb=rgb,crop512=crop(512),crop1024=crop(1024))

def save(path,obj):
    raw=(json.dumps(obj,indent=2,ensure_ascii=False)+"\n").encode()
    if path.exists():
        assert raw==path.read_bytes()
    else:
        src.save(path,raw)
    print(path,hashlib.sha256(raw).hexdigest(),flush=True)

def main():
    old=sum([load(p) for p in ["data/cases.json","data/phase2/cases.json","data/phase3/cases.json","data/phase3_grid/cases.json"]],[])
    assert len(old)==452
    pool=src.candidates()
    assert [m["id"] for m,_ in pool[:440]]==[r["coco_id"] for r in old[12:]]
    prior.OUT=prior.ROOT/ROOT
    (ROOT/"originals").mkdir(parents=True,exist_ok=True)
    skipped=[]
    seen={r["prompt"].strip().casefold() for r in old}
    selected=[]
    for rank,(m,c) in enumerate(pool[440:],441):
        key=c["caption"].strip().casefold()
        if key in seen:
            skipped.append(dict(rank=rank,coco_id=m["id"],reason="same caption"))
            continue
        seen.add(key)
        selected.append((rank,(m,c)))
        if len(selected)==200: break
    assert len(selected)==200
    with ThreadPoolExecutor(max_workers=10) as ex:
        rows=[]
        for idx, row in enumerate(ex.map(prior.image_row,[r for _,r in selected])):
            row.update(split="test",rank=selected[idx][0],ref30=(idx%4==0))
            rows.append(row)
            if len(rows)%25==0: print(len(rows),"/ 200",flush=True)
        hashes=list(ex.map(inspect,old+rows))
    for k in ("id","rgb","crop512","crop1024"):
        assert len({h[k] for h in hashes})==652,k
    save(ROOT/"audit.json",dict(prior=452,added=200,skipped=skipped,images=hashes))
    save(ROOT/"cases.json",rows)
    print("verified",len(hashes),"photos, excluded ranks",skipped,flush=True)

if __name__=="__main__": main()
