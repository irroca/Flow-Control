"""Stream model files once before running the forward jobs."""
import hashlib,json
from pathlib import Path
def main():
    inventory={}
    for model in ("base","control","siglip"):
        for f in json.loads(Path("configs/"+model+".lock.json").read_bytes()):
            p=Path("models")/model/f["path"]
            assert p.is_file() and p.stat().st_size==f["size"], p
            with p.open("rb") as s:
                actual=hashlib.file_digest(s,"sha256").hexdigest()
            assert actual==f["sha256"],p
            inventory[str(p)]=actual
        print(model,"verified",flush=True)
    p=Path("results/phase4/models.json")
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(inventory,indent=1)+"\n")
if __name__=="__main__":main()
