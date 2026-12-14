"""Compare published server tables with a local rerun, accounting for FP64 reduction order."""
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile
import json
from phase4 import design, stats, recheck

def difference(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        return max(difference(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return max(difference(a,b) for a,b in zip(x,y,strict=True))
    if x==y: return 0.0
    assert isinstance(x,(float,str)) and isinstance(y,(float,str)) and type(x)==type(y)
    return abs(float(x)-float(y))

def main():
    with TemporaryDirectory() as d:
        out=Path(d)
        target=design.OUT
        copyfile(target/"rows.csv", out/"rows.csv")
        stats.run(out,design.jobs())
        assert recheck.recheck(out)==recheck.recheck(target)==json.loads((target/"sensitivity.json").read_bytes())
        results={}
        for fp in sorted(out.glob("*")):
            read=recheck.table if fp.suffix==".csv" else lambda p: json.loads(p.read_bytes())
            delta=difference(read(fp),read(target/fp.name))
            assert delta<2e-12,fp.name
            results[fp.name]=delta
        print(json.dumps(dict(source="rows.csv",max_absolute_differences=results,
                              tolerance=2e-12,independent_contrasts=96),indent=2))

if __name__=="__main__":main()
