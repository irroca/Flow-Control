"""Make or check the delivery manifest separately from the immutable experiment lock."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path("results/phase4")
TARGET=ROOT/"files.sha256"


def files():
    items=[Path("PROJECT_REPORT.md"),Path("output/pdf/flow-control-report.pdf"),Path("configs/phase4.lock.json"),
           Path("results/phase3/files.sha256"),Path("results/phase2/files.sha256"),Path("results/integrity.sha256")]
    for pattern in ("phase4/*","tests/test_phase4*.py","docs/phase4*.md","data/phase4/**/*","results/phase4/**/*",
                    "logs/phase4/generate_*.log","logs/phase4/thermal*","logs/phase4/run.log",
                    "logs/phase4/timings.log","logs/phase4/verification.log","logs/phase4/score.log",
                    "logs/phase4/weights.log","logs/phase4/unittest.log","logs/phase4/data.log"):
        items.extend(Path(".").glob(pattern))
    return sorted({p for p in items if p.is_file() and p!=TARGET and "__pycache__" not in p.parts
               and p.name!=".DS_Store" and not p.name.startswith("._") and p.suffix not in {".pyc",".tmp"}})


def payload():
    for filename in ("audit-remote.json","audit-local.json","decision.json","sensitivity.json","rescore.json",
                     "index.html","rows.csv","latency/p0/summary.csv","latency/panel/summary.csv",
                     "blind/public/index.html","figures/examples.jpg","figures/reference.jpg"):
        assert (ROOT/filename).is_file(),filename
    assert Path("PROJECT_REPORT.md").is_file()
    assert Path("output/pdf/flow-control-report.pdf").read_bytes().startswith(b"%PDF-")
    remote=json.loads((ROOT/"audit-remote.json").read_bytes())
    local=json.loads((ROOT/"audit-local.json").read_bytes())
    assert remote.pop("verified_raw_png")==1700 and local.pop("verified_raw_png")==0
    assert local==remote and remote["status"]=="complete" and remote["csv_rows"]==1700
    assert remote["physical_calls"]==dict(dit=10200,control=7000,head=400)
    assert json.loads((ROOT/"rescore.json").read_bytes())["images"]==72
    assert len(list((ROOT/"sheets").glob("*.jpg")))==400
    assert len(list((ROOT/"blind/public/images").glob("*.png")))==96
    assert len(list(Path("data/phase4/originals").glob("*.jpg")))==200
    for p in ("results/integrity.sha256","results/phase2/files.sha256","results/phase3/files.sha256"):
        for line in Path(p).read_text().splitlines():
            h,filename=line.split("  ",1)
            assert sha256(Path(filename).read_bytes()).hexdigest()==h,filename
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in files())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true",help="Issue a new delivery receipt once")
    args=ap.parse_args()
    data=payload()
    if args.create:
        with TARGET.open("x") as f:
            f.write(data)
    if TARGET.read_text()!=data:
        raise ValueError("Delivery manifest differs from local payload. Inspect with sha256sum -c.")
    print("Verified",len(data.splitlines()),"files.",sha256(data.encode()).hexdigest())
