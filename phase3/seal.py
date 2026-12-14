"""Validate local links and write a content inventory after the study and figures are complete."""
import hashlib,json,re
from pathlib import Path
from PIL import Image
from phase3.blind import identifier
from phase3.data import jobs

ROOT=Path("results/phase3")

def data(p): return json.loads(p.read_bytes())
def hashfile(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def check_previews():
    key=data(ROOT/"blind/key.json")
    assert len(key["items"])==32 and identifier(key["items"])==key["study"]
    for i,row in enumerate(key["items"]):
        path=ROOT/"test/trace"/(row["id"]+"_"+str(row["seed"])+".json")
        records=data(path)["outputs"]
        assert [records[row[k]]["image_hash"] for k in ("left","right")]==row["source_hashes"]
        assert all(hashfile(ROOT/"blind/public/images"/f"{i}_{k}.png")==v for k,v in row["files"].items())
    for c,s in jobs("test",2):
        assert (ROOT/"test/sheets"/f'{c["id"]}_{s}.jpg').is_file()
    if (ROOT/"demo/sample.json").exists():
        row=data(ROOT/"demo/sample.json")
        assert row["calls"]==dict(dit=6,control=2,head=1)
        c,s=next(jobs("val"))
        v=data(ROOT/"val/trace"/f'{c["id"]}_{s}.json')
        with Image.open(ROOT/"demo/result.png") as im:
            assert hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()==row["image_hash"]==v["outputs"]["conv"]["image_hash"]

    if (ROOT/"demo_grid/sample.json").exists():
        row=data(ROOT/"demo_grid/sample.json")
        assert row["calls"]==dict(dit=6,control=2,head=1)
        v=data(ROOT/"grid/trace/coco000000454798_74123.json")
        with Image.open(ROOT/"demo_grid/result.png") as im:
            assert hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()==row["image_hash"]==v["arms"]["move_conv"]["rgb"]

def main():
    check_previews()
    from phase3 import gridblind
    gridblind.verify(data(gridblind.OUT/"key.json"))
    for study in ["test","grid","grid_refs"]:
        assert len(list((ROOT/study/"sheets").glob("*.jpg")))==64
    for demo in ("demo","demo_grid"):
        assert (ROOT/demo/"sample.json").is_file()
    files={Path("README.md"),Path("data/phase3/cases.json"),Path("data/phase3_grid/cases.json")}
    files.update(Path("configs").glob("phase3*.json"))
    files.update(Path("tests").glob("test_phase3*.py"))
    files.update(Path("docs").glob("phase3*.md"))
    files.update(p for p in Path("phase3").iterdir() if p.is_file() and p.suffix in (".py",".html",".sh"))
    for p in files:
        if p.suffix==".md":
            for href in re.findall(r'\]\(([^)]+)\)',p.read_text()):
                if "://" not in href and not href.startswith("#"):
                    assert (p.parent/href.split("#")[0]).exists(),(p,href)
    inventory=ROOT/"files.sha256"
    files.update(p for p in ROOT.rglob("*") if p.is_file() and p!=inventory and not p.name.startswith("."))
    inventory.write_text("".join(f"{hashfile(p)}  {p}\n" for p in sorted(files)))
    print("Checked links, blind key, demo and inventoried",len(files),"files.")

if __name__=="__main__": main()

