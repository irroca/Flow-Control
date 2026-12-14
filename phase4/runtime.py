"""Summarize the timing logs of the quality batch separately from isolated latency."""
from datetime import datetime
import csv
import json
from pathlib import Path

from phase4.design import OUT, jobs

LOG = Path("logs/phase4")


def thermal(file, header=False):
    with file.open() as fp:
        rows = list(csv.reader(fp,skipinitialspace=True))[int(header):]
    assert rows and all(len(r)==7 for r in rows)
    return dict(samples=len(rows),gpu_ids=sorted(set(int(r[1]) for r in rows)),
                min_c=min(int(r[2]) for r in rows),max_c=max(int(r[2]) for r in rows),
                sw_active=sum(r[4]=="Active" for r in rows),hw_active=sum(r[5]=="Active" for r in rows))


def main():
    logs = sorted(LOG.glob("generate_20261213T073852_gpu*.log"))
    assert len(logs)==4 and (LOG/"run.log").read_text().endswith("Generation exit 0\n")
    times=[]
    assigned = {}
    for rank,p in enumerate(logs):
        lines=p.read_text().splitlines()
        assert lines[-1]==f"Complete {rank}"
        entries=[x.split() for x in lines if x.startswith("2026-12-13T")]
        assert len(entries)==100
        for i,(time,n,total,name,seed,kind,wall) in enumerate(entries):
            assert (name,int(seed)) not in assigned
            assigned[name,int(seed)]=kind
            assert int(n)==i+1 and int(total)==100
            times.append((datetime.fromisoformat(time), float(wall)))
    assert assigned == {(c["id"],s):"ref" if c["ref30"] else "main" for c,s in jobs()}
    first=min(times)
    batch=dict(groups=len(assigned),groups_per_worker=100,workers=4,
               first_completed_utc=first[0].isoformat(),last_completed_utc=max(times)[0].isoformat(),
               approximate_wall_s=(max(times)[0]-first[0]).total_seconds()+first[1],
               summed_worker_seconds=sum(sec for _,sec in times),
               scope="Per-group generation, including saved PNGs and metadata; excludes startup/preflight and final scoring.",
               telemetry_partial=thermal(LOG/"thermal.log"))
    data={"generation":batch}
    for tag in ["p0","panel"]:
        log=LOG/f"thermal_{tag}.csv"
        if log.exists():
            data[tag]=thermal(log,True)
            env=json.loads((OUT/"latency"/tag/"environment.json").read_bytes())
            assert env["status"]=="complete" and data[tag]["gpu_ids"]==[int(env["gpu"])]
    print(json.dumps(data,indent=2,allow_nan=False))


if __name__=="__main__":main()
