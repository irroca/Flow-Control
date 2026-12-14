"""Audit the sealed local copy without model weights. Only main() writes the final checksums."""
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image

from phase2.analyze import CORE, PAIRS, verify
from phase2.design import load
from phase2.seal import read_snapshot, provenance

OUT = Path("results/phase2")
COLOR_ARMS = ("front", "back_eq", "hold", "full")
TAIL_ARMS = ("front", "hold", "full", "off")
TIMED = ("off", "front", "back_eq", "spread", "hold", "full")
DENSITY = ("low", "mid", "high")


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def table(name, keys, expected=None, n=None):
    """Require complete, non-ragged CSVs with no duplicate headers or primary keys."""
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        require(header and len(set(header)) == len(header), f"{name}: bad columns")
        data = {}
        for row in reader:
            require(None not in row and None not in row.values(), f"{name}: malformed line {reader.line_num}")
            key = tuple(row[k] for k in keys.split())
            require(all(key) and key not in data, (name, "empty or repeated key", key))
            data[key] = row
    if expected is not None:
        want = {tuple(map(str, k)) for k in expected}
        require(data.keys() == want, (name, "missing", sorted(want-data.keys())[:2],
                                      "unexpected", sorted(data.keys()-want)[:2]))
    if n is not None:
        require(len(data) == n, (name, len(data), "expected", n))
    return data


def check(row, tol=1e-11, **values):
    for k, value in values.items():
        if isinstance(value, str):
            ok = row[k] == value
        else:
            ok = abs(float(row[k]) - float(value)) <= tol
        if not ok:
            key = tuple(row.get(f) for f in ("id", "arm", "contrast", "metric"))
            raise ValueError(f"{key}: {k} = {row[k]}, expected {value}")


def preview(path, size):
    fmt = "PNG" if path.suffix == ".png" else "JPEG"
    with Image.open(path) as im:
        require(im.size == size and im.format == fmt, path)
        im.verify()
    # verify() alone does not decode JPEG scan data.
    with Image.open(path) as im:
        im.load()


def samples(cfg, n):
    return np.random.default_rng(cfg["bootstrap_seed"]).integers(n, size=(cfg["bootstrap_reps"], n))


def interval(x, idx):
    return np.quantile(x[idx].mean(axis=1), [.025, .975], axis=0)


def check_base(cfg, cases, counts):
    raw = read_snapshot(cfg, cases)
    json.dumps(raw, allow_nan=False)
    blocks = verify(raw, cfg, cases)
    info = json.loads((OUT/"verification.json").read_bytes())
    check(info, **provenance(cfg, cases), device="cpu", precision="float32",
          physical_dit=sum(r["computed_dit"] for r in raw),
          physical_control=sum(r["computed_control"] for r in raw),
          probes=sum(r["diagnostic_dit"] for r in raw), max_peak_gib=max(r["peak_gib"] for r in raw))
    keys = [(r["id"], str(r["seed"]), r["arm"]) for r in raw]
    tab = table("rows.csv", "id seed arm", keys, 2880)
    require(list(tab) == keys, "CSV order differs from sealed traces")
    sealed = table("blocks.csv", "id", ((c["id"],) for c in cases))
    for name, b in blocks.items():
        group = [b[a] for a in cfg["arms"]]
        check(sealed[name,], scores_sha256=sha256(json.dumps(group).encode()).hexdigest())
        require(len({r["foil"] for r in group}) == 1, f"Unpaired foil in {name}")
    require(len({r["noise_hash"] for r in raw}) == len(cases), "Noise repeated across photos")
    for r, key in zip(raw, keys, strict=True):
        row = tab[key]
        scalars = {k: "" if v is None else str(v) for k,v in r.items() if not isinstance(v, list)}
        check(row, **scalars)
        require(all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in
                    ("image_hash","noise_hash","condition_hash","text_hash","pooled_hash")), key)
        require(r["n_dit"] == len(r["update_norms"]) == 6 and r["cfg_batch"] == 2
                and r["resolution"] == cfg["resolution"] and r["net_f1"] == r["excess_f1"], key)
        require(0 <= r["computed_control"] <= r["n_control"]
                and r["computed_control"] <= r["computed_dit"] <= 6
                and r["n_control"]-r["computed_control"] <= 6-r["computed_dit"], key)
        diagnostic = 6 if r["split"] == "dev" and r["arm"] == "full" else 0
        require(len(r["probe"]) == r["diagnostic_dit"] == diagnostic, key)
        require((r["color_margin"] is None) == (r["foil"] is None), key)
        folder = OUT/"thumbs"/key[0]/key[1]
        preview(folder/(key[2]+".jpg"), (384,384))
        counts["verified_previews"] += 1
        if key[2] == "front":
            preview(folder/"control.png", (384,384))
            counts["verified_previews"] += 1
    counts["unique_rows"] = len(tab)
    require(counts["verified_previews"] == 3200, "Wrong number of previews")
    stock = json.loads((OUT/"stock.json").read_bytes())
    base = blocks[cases[0]["id"]]["full"]
    check(stock, id=base["id"], seed=base["seed"], prompt_tensors_equal=4,
          stock_rgb_sha256=base["image_hash"], cached_rgb_sha256=base["image_hash"])
    return blocks, tab


def check_main(cfg, blocks, tab, counts):
    pairs = [f"{a}-{b}" for a,b in PAIRS]
    groups = list(product(("dev","test"), ("all",*DENSITY)))
    summary = table("summary.csv", "split group arm",
                    ((s,g,a) for s,g in groups for a in cfg["arms"]))
    contrasts = table("contrasts.csv", "split group contrast metric",
                      ((s,g,p,m) for s,g in groups for p in pairs for m in (CORE if g=="all" else CORE[:3])))
    per = table("per_image.csv", "id", ((i,) for i in blocks))
    for split, group in groups:
        order = sorted((i for i,b in blocks.items() if b["front"]["split"] == split),
                       key=lambda i: (blocks[i]["front"]["density"], i))
        ids = order if group == "all" else np.array_split(order, 3)[DENSITY.index(group)]
        metrics = CORE if group == "all" else CORE[:3]
        n = len(ids)
        if group != "all":
            for name in ids:
                b = blocks[name]
                seed = b["front"]["seed"]
                for a in cfg["arms"]:
                    check(tab[name, str(seed), a], density_group=group)
                check(per[name,], split=split, seed=seed, density_group=group, density=b["front"]["density"],
                      **{f"{a}-{c}_{m}": b[a][m]-b[c][m] for a,c in PAIRS for m in metrics})
        for a in cfg["arms"]:
            base = blocks[ids[0]][a]
            check(summary[split,group,a], n=n, area=base["area"], n_control=base["n_control"],
                  applications=sum(v>0 for v in base["applied"]),
                  **{m: np.mean([blocks[i][a][m] for i in ids]) for m in metrics})
        for a,b in PAIRS:
            for m in metrics:
                row = contrasts[split,group,f"{a}-{b}",m]
                x = np.array([blocks[i][a][m]-blocks[i][b][m] for i in ids])
                check(row, n=n, delta=x.mean(), median=np.median(x), min_id=ids[x.argmin()], max_id=ids[x.argmax()],
                      wins=(x>0).sum(), ties=(x==0).sum(), losses=(x<0).sum())
                if (split,group) == ("test","all"):
                    counts["recomputed_deltas"] += 1
                    if (a,b) == ("front","back_eq") and m in ("net_f1","siglip"):
                        lo,hi = interval(x, samples(cfg,n))
                        check(row, low=lo, high=hi)
                        counts["recomputed_primary_intervals"] += 1
    require(counts["recomputed_deltas"] == 294 and counts["recomputed_primary_intervals"] == 2,
            "Missing primary comparisons")
    decision = json.loads((OUT/"decision.json").read_bytes())
    lower = {m:float(contrasts["test","all","front-back_eq",m]["low"]) for m in ("net_f1","siglip")}
    require(decision == dict(contrast="front-back_eq", n=304, structure=lower["net_f1"]>0,
                             text=lower["siglip"]>-.005, rules=dict(net_f1_lower_gt=0, siglip_lower_gt=-.005)),
            "Primary decision disagrees with intervals")
    probe = table("probe.csv", "step", ((j,) for j in range(1,7)))
    dev = [b["full"] for b in blocks.values() if b["full"]["split"]=="dev"]
    grid = dev[0]["sigmas"]
    for j in range(6):
        dv, impulse, off = np.array([r["probe"][j] for r in dev]).T
        step = grid[j]-grid[j+1]
        np.testing.assert_allclose(impulse, dv*step, rtol=1e-5)
        check(probe[str(j+1),], n=len(dev), sigma=grid[j], delta_sigma=step, dv_rms=dv.mean(),
              impulse=impulse.mean(), impulse_median=np.median(impulse), off_rms=off.mean(),
              relative_dv=(dv/off).mean())


def check_colors(cfg, cases, blocks, counts):
    # Derive the eligible keys independently, without importing the Torch scorer.
    swaps = {"red":"blue","blue":"red","green":"yellow","yellow":"green"}
    pattern = re.compile(r"\b(red|blue|yellow|green|orange|purple)\b", re.I)
    prompts = {}
    for c in cases:
        hits = pattern.findall(c["prompt"].lower())
        if c["split"]=="test" and len(hits)==1 and hits[0] in swaps:
            prompts[c["id"]] = c["prompt"], pattern.sub(swaps[hits[0]], c["prompt"].lower())
    require(len(prompts)==22, "Unexpected foil subset")
    ids = list(prompts)
    idx = samples(cfg,len(ids))
    foils = table("color_foils.csv","split arm",product(["test"],cfg["arms"]))
    for arm in cfg["arms"]:
        x = np.array([blocks[i][arm]["color_margin"] for i in ids])
        lo,hi = interval(x,idx)
        check(foils["test",arm], n=len(ids), correct=(x>0).sum(), mean=x.mean(), low=lo, high=hi)
    data = table("colors/raw.csv","id arm",product(ids,COLOR_ARMS))
    summary = table("colors/summary.csv","arm",((a,) for a in COLOR_ARMS))
    contrasts = table("colors/contrasts.csv","left right",combinations(COLOR_ARMS,2))
    for name, (prompt,alt) in prompts.items():
        preview(OUT/"colors/pairs"/(name+".jpg"), (1320,862))
        require(len({data[name,a]["text_hash_alt"] for a in COLOR_ARMS})==1, name)
        for a in COLOR_ARMS:
            row, r = data[name,a], blocks[name][a]
            check(row, seed=r["seed"], prompt=prompt, condition_hash=r["condition_hash"], noise_hash=r["noise_hash"],
                  image_hash_orig=r["image_hash"], text_hash_orig=r["text_hash"], net_orig=r["net_f1"], f1_orig=r["f1"])
            require(row["alt_prompt"].lower()==r["foil"]==alt and row["text_hash_alt"]!=r["text_hash"], name)
            require(all(re.fullmatch("[0-9a-f]{64}",row[k]) for k in ("text_hash_alt","image_hash_alt")), name)
            oo,oa,ao,aa = (float(row[k]) for k in ("s_orig_orig","s_orig_alt","s_alt_orig","s_alt_alt"))
            require(all(abs(v)<=1.00001 for v in (oo,oa,ao,aa)), name)
            mo, ma = oo-oa, aa-ao
            change = float(row["net_alt"])-r["net_f1"]
            check(row, tol=1e-5, s_orig_orig=r["siglip"], s_orig_alt=r["siglip"]-r["color_margin"])
            check(row, margin_orig=mo, margin_alt=ma, delta=mo+ma, delta_positive=int(mo+ma>0),
                  orig_hit=int(mo>0), alt_hit=int(ma>0), both_hit=int(mo>0 and ma>0),
                  net_change=change, abs_net_change=abs(change), f1_change=float(row["f1_alt"])-r["f1"])
            counts["matched_color_pairs"] += 1
    metrics = "delta delta_positive both_hit orig_hit alt_hit margin_orig margin_alt net_orig net_alt net_change abs_net_change f1_orig f1_alt f1_change pair_f1 pair_excess_f1".split()
    panel = {a:np.array([[float(data[i,a][m]) for m in metrics] for i in ids]) for a in COLOR_ARMS}
    for key,row in [*summary.items(), *contrasts.items()]:
        x = panel[key[0]] if len(key)==1 else panel[key[0]]-panel[key[1]]
        lo,hi = interval(x,idx)
        check(row, n=len(ids))
        for j,m in enumerate(metrics):
            check(row, **{m:x[:,j].mean(),m+"_low":lo[j],m+"_high":hi[j]})
            if len(key)==1 and m in {"delta_positive","both_hit","orig_hit","alt_hit"}:
                check(row, **{m+"_n":x[:,j].sum()})
    preview(OUT/"colors/overview.jpg", (1320,431*((len(ids)+1)//2)))
    info = json.loads((OUT/"colors/verification.json").read_bytes())
    original = blocks[ids[0]]["front"]["experiment"]
    edited = sha256(original.encode()+Path("phase2/intervene.py").read_bytes()+Path("phase2/score.py").read_bytes())
    check(info, original=original, edited=edited.hexdigest(), manifest=cfg["manifest_sha256"],
          scoring=sha256(Path("phase2/colors.py").read_bytes()).hexdigest(),
          siglip_lock=sha256(Path("configs/siglip.lock.json").read_bytes()).hexdigest(),
          device="cpu", dtype="float32", photos=len(ids), pairs=len(data), verified_pngs=2*len(data),
          bootstrap_seed=cfg["bootstrap_seed"], bootstrap_reps=cfg["bootstrap_reps"])


def check_tail(cfg, cases, blocks, counts):
    ids = [c["id"] for c in cases if c["split"]=="dev"]
    arms = (*TAIL_ARMS, *(a+"_split" for a in TAIL_ARMS), "full30")
    comparisons = (*TAIL_ARMS, *(a+"_minus_off" for a in TAIL_ARMS if a!="off"))
    metrics = "net_f1 net_512 siglip f1 hf_share fine middle coarse pred_density".split()
    data = table("tail/rows.csv", "id arm", product(ids,arms))
    summary = table("tail/summary.csv", "arm", ((a,) for a in arms))
    contrasts = table("tail/contrasts.csv", "contrast metric", product(comparisons,metrics))
    for i in ids:
        preview(OUT/"tail"/(i+".jpg"), (1570,776))
        for a in arms:
            row = data[i,a]
            reference = blocks[i]["full" if a=="full30" else a.removesuffix("_split")]
            steps = 30 if a=="full30" else 6
            calls = 30 if a=="full30" else reference["n_control"]
            check(row, seed=reference["seed"], n_dit=steps, n_control=calls, area=reference["area"])
            require(re.fullmatch("[0-9a-f]{64}",row["image_hash"]), (i,a))
            energies = [float(row[m]) for m in ("fine","middle","coarse")]
            check(row,hf_share=energies[0]/sum(energies))
            if a in TAIL_ARMS:
                check(row, image_hash=reference["image_hash"], net_f1=reference["net_f1"],
                      pred_density=reference["pred_density"], f1=reference["f1"])
                check(row, tol=1e-5, siglip=reference["siglip"])
                counts["matched_default_grid"] += 1
    panel = {a: np.array([[float(data[i,a][m]) for m in metrics] for i in ids]) for a in arms}
    for a,x in panel.items():
        check(summary[a,], n=len(ids), **dict(zip(metrics,x.mean(0))))
    idx = samples(cfg,len(ids))
    for label in comparisons:
        a = label.removesuffix("_minus_off")
        x = panel[a+"_split"] - panel[a]
        if label!=a:
            x -= panel["off_split"] - panel["off"]
        lo,hi = interval(x,idx)
        for j,m in enumerate(metrics):
            check(contrasts[label,m], n=len(ids), delta=x[:,j].mean(), low=lo[j], high=hi[j],
                  wins=(x[:,j]>0).sum())
            counts["recomputed_tail_intervals"] += 1
    return data


def check_timing(base, counts):
    for name in ("timing", "timing_shared"):
        if not (OUT/(name+".csv")).exists():
            require(not (OUT/(name+"_summary.csv")).exists(), f"Missing raw {name} data")
            continue
        rounds = range(1,8)
        rows = table(name+".csv", "round arm", product(rounds,TIMED))
        summary = table(name+"_summary.csv", "arm", ((a,) for a in TIMED))
        # The same PRNG shuffles the preceding round's order in clock.py.
        order, rng, expected = list(TIMED), random.Random(3578), []
        for j in rounds:
            rng.shuffle(order)
            expected.extend((str(j),a) for a in order)
        require(list(rows)==expected, f"Unexpected randomized round order in {name}")
        require(len({r["gpu"] for r in rows.values()})==1, f"Multiple GPUs in {name}")
        clients = [int(r[k]) for r in rows.values() for k in ("clients_before","clients_after")]
        require(min(clients)>=1 and (name!="timing" or max(clients)==1), f"Invalid client count in {name}")
        for (_,a),r in rows.items():
            check(r, image_hash=base[a]["image_hash"], computed_dit=6, computed_control=base[a]["n_control"])
            require(float(r["seconds"])>0 and float(r["peak_gib"])>0, r)
        times = {a:np.array([float(rows[str(j),a]["seconds"]) for j in rounds]) for a in TIMED}
        for a,x in times.items():
            full = times["full"]
            check(summary[a,], n=7, median=np.median(x), min=x.min(), max=x.max(), p90=np.quantile(x,.9),
                  median_paired_saving=np.median(1-x/full), faster=(x<full).sum(), clients_min=min(clients),
                  clients_max=max(clients), peak_gib=max(float(rows[str(j),a]["peak_gib"]) for j in rounds))
        counts[name+"_measurements"] = len(rows)
    if (OUT/"latency_interrupted.csv").exists():
        counts["excluded_interrupted_measurements"] = len(table("latency_interrupted.csv","round arm"))
    require(counts["timing_measurements"] or counts["timing_shared_measurements"], "No complete timing series")


def check_supplements(cfg, cases, blocks, tail, counts):
    """Check auxiliary table coverage and tie the generated diagnostics to the main and grid runs."""
    for folder in ("detail","coarse"):
        for suffix in ("", "/dev", "/calibration"):
            prefix = folder + suffix + "/"
            if suffix and not (OUT/prefix/"per_image.csv").exists():
                continue
            calibration = suffix=="/calibration"
            splits = ["test"] if calibration else (["dev"] if suffix else ["dev","test"])
            subset = [c for c in cases if c["split"] in splits]
            arms = ("original","blur","noise","blur_noise") if calibration else cfg["arms"]
            if folder=="detail":
                rows = table(prefix+"per_image.csv","id arm", product([c["id"] for c in subset],arms))
                table(prefix+"summary.csv","split arm",product(splits,arms))
                table(prefix+"contrasts.csv","split contrast metric",n=(4 if calibration else 5)*len(splits))
                for c,a in product(subset,arms):
                    i = c["id"]
                    r = rows[i,a]
                    energies = [float(r[k]) for k in ("fine","middle","coarse")]
                    check(r, split=c["split"], hf_share=energies[0]/sum(energies))
                    if calibration:
                        check(r,seed=c["coco_id"])
                    else:
                        ref = blocks[i][a]
                        check(r,seed=ref["seed"],image_hash=ref["image_hash"])
                        if (i,a) in tail:
                            check(r,hf_share=tail[i,a]["hf_share"])
            else:
                sizes = (512,256)
                rows = table(prefix+"per_image.csv","id arm size",product([c["id"] for c in subset],arms,sizes))
                table(prefix+"summary.csv","split size group arm",product(splits,sizes,("all",*DENSITY),arms))
                table(prefix+"contrasts.csv","split size group contrast metric",n=96*len(splits))
                for (i,a,size),r in rows.items():
                    ref = blocks[i][a]
                    check(r, split=ref["split"], seed=ref["seed"], density=ref["density"],
                          net_f1=float(r["f1"])-float(r["shift_f1"]), excess_f1=r["net_f1"])
                    if (i,a) in tail and size=="512":
                        check(r, net_f1=tail[i,a]["net_512"])
            if not suffix:
                counts[folder+"_rows"] = len(rows)
    auxiliary = {
        "audit/arms.csv":("arm",5), "audit/photos.csv":("id arm",40),
        "audit/contrasts.csv":("left right metric",30), "audit/leave_one_out.csv":("left right metric omitted",240),
        "audit/prefix_norms.csv":("left right id seed step",160),
        "audit/sensitivity.csv":("low high radius left right metric",80),
        "calibration/per_image.csv":("id kind",1920), "calibration/summary.csv":("split bin kind",48),
    }
    for name,(key,n) in auxiliary.items():
        if (OUT/name).exists():
            table(name,key,n=n)


def check_factorial(cfg, cases, tail, counts):
    from phase2.factorial import identity
    from phase2.design import fingerprint
    ids = [c["id"] for c in cases if c["split"] == "dev"]
    grids = ("default","split")
    arms = ("full","early","late","hold")
    fields = "net_f1 net_512 siglip hf_share fine middle coarse f1 pred_density".split()
    data = table("factorial/rows.csv", "id grid arm", product(ids,grids,arms))
    summary = table("factorial/summary.csv", "grid arm", product(grids,arms))
    coeff = {"early":(-.5,.5,-.5,.5), "late":(-.5,-.5,.5,.5), "interaction":(1,-1,-1,1),
             "hold-full":(-1,0,0,1), "late-early":(0,-1,1,0)}
    contrasts = table("factorial/contrasts.csv", "grid effect metric",
                      product((*grids,"split-default"),coeff,fields))
    info = json.loads((OUT/"factorial/verification.json").read_bytes())
    fp = fingerprint(cfg)
    check(info, experiment=identity(cfg), main=fp, photos=16, new=64, paired=64,
          tail=sha256(fp.encode()+Path("phase2/tail.py").read_bytes()).hexdigest(),
          rows_sha256=sha256((OUT/"factorial/rows.csv").read_bytes()).hexdigest(),
          score_script=sha256(Path("phase2/factor_score.py").read_bytes()).hexdigest())
    for name in ids:
        preview(OUT/"factorial/crop"/(name+".png"), (1480,674))
        for g,a in product(grids,arms):
            r = data[name,g,a]
            check(r, seed=tail[name,"full"]["seed"], n_control={"full":6,"early":4,"late":4,"hold":2}[a])
            require(re.fullmatch("[0-9a-f]{64}",r["image_hash"]), (name,g,a))
            if a in ("full","hold"):
                anchor = tail[name,a+("_split" if g=="split" else "")]
                check(r,image_hash=anchor["image_hash"])
                for m in fields:
                    check(r,tol=1e-5 if m=="siglip" else 1e-12,**{m:float(anchor[m])})
                counts["matched_factorial_anchors"] += 1
            else:
                counts["new_factorial_renders"] += 1
    panels = {g:np.array([[[float(data[i,g,a][m]) for m in fields] for i in ids] for a in arms]) for g in grids}
    for g,a in product(grids,arms):
        check(summary[g,a], n=len(ids), **dict(zip(fields, panels[g][arms.index(a)].mean(0))))
    panels["split-default"] = panels["split"] - panels["default"]
    idx = samples(cfg,len(ids))
    for g,eff in product(panels,coeff):
        x = np.tensordot(coeff[eff],panels[g],axes=1)
        lo,hi = interval(x,idx)
        for j,m in enumerate(fields):
            # Sign counts can be sensitive to cancellation when four cell values agree.
            check(contrasts[g,eff,m], n=len(ids), delta=x[:,j].mean(), low=lo[j], high=hi[j])
            counts["recomputed_factorial_intervals"] += 1


def check_extras(cfg, cases, counts):
    from phase2.design import seed_for
    from phase2.diagnostics import joint, anchor
    data = table("joint.csv","contrast group",n=16)
    for r in joint(cases):
        check(data[r["contrast"],r["group"]],**r)
    ref = table("tail/reference.csv","contrast metric",n=56)
    for r in anchor(cfg,cases):
        check(ref[r["contrast"],r["metric"]],**r)
    checksums = []
    for i,c in enumerate(cases):
        folder = OUT / "thumbs" / c["id"] / str(seed_for(cfg,i))
        for file in ["control.png"]+[a+".jpg" for a in cfg["arms"]]:
            checksums.append(sha256((folder/file).read_bytes()).hexdigest())
    gallery = json.loads((OUT/"gallery_check.json").read_bytes())
    check(gallery, verified=len(checksums), rgb=2880, controls=320,
          preview_digest=sha256("".join(checksums).encode()).hexdigest(), manifest=cfg["manifest_sha256"])
    counts["matched_source_previews"] = len(checksums)


def main():
    cfg,cases = load()
    counts = Counter()
    blocks,tab = check_base(cfg,cases,counts)
    check_main(cfg,blocks,tab,counts)
    check_colors(cfg,cases,blocks,counts)
    tail = check_tail(cfg,cases,blocks,counts)
    check_timing(blocks[cases[0]["id"]],counts)
    check_supplements(cfg,cases,blocks,tail,counts)
    check_factorial(cfg,cases,tail,counts)
    check_extras(cfg,cases,counts)
    # No output is updated until all checks have succeeded.
    (OUT/"checks.json").write_text(json.dumps(dict(counts),indent=2)+"\n")
    targets = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="files.sha256")
    (OUT/"files.sha256").write_text("".join(sha256(p.read_bytes()).hexdigest()+"  "+str(p)+"\n" for p in targets))
    print(dict(counts))
    print("Checksums",len(targets))


if __name__=="__main__":
    main()
