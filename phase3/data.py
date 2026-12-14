"""Disjoint samples and reusable SD3.5 prompt embeddings for the phase 3 pilot."""
from pathlib import Path
import hashlib
import json
from phase2.design import load as prior

MANIFEST=Path("data/phase3/cases.json")
SHA="929811fe30a9ddc15017cc76a1779205eb565294b83bb7baca4343fa98fd5051"
SEED=93821

def load():
    cfg,old=prior()
    payload=MANIFEST.read_bytes()
    assert hashlib.sha256(payload).hexdigest()==SHA
    cases=json.loads(payload)
    assert [c["split"] for c in cases]==["train"]*48+["val"]*8+["test"]*32
    for key in ("id","rgb_sha256","prompt"):
        assert len({c[key] for c in cases+old})==408
    return cfg,cases

def jobs(split,replicas=1):
    _,cases=load()
    for i,c in enumerate(cases):
        if c["split"]==split:
            for rep in range(replicas):
                yield c,SEED+i+1000*rep

if __name__=="__main__":
    from phase2.intervene import encode
    from phase2.encode import read
    cfg,cases=load()
    encode([(c,SEED+i,c["prompt"]) for i,c in enumerate(cases)])
    read(cfg["negative"],"cpu")
    print("88 embeddings + original negative ready")
