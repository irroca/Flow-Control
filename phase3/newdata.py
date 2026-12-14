"""Independent continuation of the frozen COCO sample order for the grid experiment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,hashlib
from phase3 import prepare,data

ROOT=Path("data/phase3_grid")
PATH=ROOT/"cases.json"

def main():
    seen,pool=prepare.prior_data()
    _,prior=data.load()
    assert [m["id"] for m,c in pool[:88]]==[c["coco_id"] for c in prior]
    seen.update(c["rgb_sha256"] for c in prior)
    assert len(seen)==420
    prepare.OUT=prepare.ROOT/ROOT
    (ROOT/"originals").mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows=list(ex.map(prepare.image_row,pool[88:120]))
    assert len(rows)==32 and len(seen.union(r["rgb_sha256"] for r in rows))==452
    prompts={c["prompt"] for c in json.loads(Path("data/cases.json").read_bytes())}
    prompts.update(c["prompt"] for c in json.loads(Path("data/phase2/cases.json").read_bytes())+prior)
    for c in rows:
        assert c["prompt"] not in prompts
        prompts.add(c["prompt"])
        c["split"]="test"
    output=(json.dumps(rows,indent=2,ensure_ascii=False)+"\n").encode()
    if PATH.exists(): assert PATH.read_bytes()==output
    else: PATH.write_bytes(output)
    print(len(rows),hashlib.sha256(output).hexdigest())

if __name__=="__main__": main()

