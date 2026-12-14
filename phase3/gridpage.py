"""Offline comparison and consistently chosen examples for the independent grid trial."""
from pathlib import Path
from collections import defaultdict
import json,csv
from PIL import Image
from phase2.figures import figure,INK,TEAL,MUTED,RUST
from phase3.newdata import PATH

ROOT=Path("results/phase3/grid")
def main():
    meta=json.loads(PATH.read_bytes())
    dec=json.loads((ROOT/"decision.json").read_bytes())
    with (ROOT/"by_seed.csv").open() as f:
        rows={(r["id"],r["metric"]):r for r in csv.DictReader(f)}
    source=defaultdict(list)
    with (ROOT/"rows.csv").open() as f:
        for r in csv.DictReader(f):
            if r["arm"]=="split": source[r["id"]].append(int(r["seed"]))
    items=[]
    for c in meta:
        name=c["id"]
        seeds=sorted(source[name])
        assert len(seeds)==2
        files=[f"sheets/{name}_{s}.jpg" for s in seeds]
        for f in files:
            with Image.open(ROOT/f) as im:
                assert im.width==1564 and 385<=im.height<540
                im.verify()
        items.append(dict(id=name,files=files,prompt=c["prompt"],seeds=seeds,
                  f=float(rows[name,"net_512"]["delta"]),t=float(rows[name,"siglip"]["delta"]),
                  large=float(rows[name,"net_f1"]["delta"])))
    items.sort(key=lambda r:r["f"])
    page=Path("phase3/gridpage.html").read_text()
    out=dict(items=items,decision=dec)
    refs=ROOT.parent/"grid_refs"
    if (refs/"audit.json").exists():
        with (refs/"per_image.csv").open() as f:
            summary={(r["id"],r["arm"]):r for r in csv.DictReader(f)}
        for c in items:
            c["reference"]=["../grid_refs/"+s for s in c["files"]]
            for filename in c["reference"]:
                with Image.open(ROOT/filename) as im:
                    assert im.width==1564
                    im.verify()
            a,b=(summary[c["id"],arm] for arm in ("move_conv","full"))
            c["vs_full"]=[float(a[k])-float(b[k]) for k in ("net_512","siglip","net_f1")]
        out["references"]=json.loads((refs/"audit.json").read_bytes())
    (ROOT/"index.html").write_text(page.replace("__PAYLOAD__",json.dumps(out,ensure_ascii=False).replace("<",r"\u003c")))
    im,draw,t=figure((1760,1300))
    t(43,57,"把末次求值移到开头，再校正最后一个大步",43,INK,True)
    t(45,116,"第二批独立测试  /  32 张照片  /  四组均为 6 次主干、2 次控制  /  双种子均差，图片固定展示第一个种子",24,MUTED)
    for j,a in enumerate(("输入边缘","末段平分","仅修正速度","仅移动节点","移位和修正")):
        t(356+j*309,180,a,25,TEAL if j==4 else INK,True,"mm")
    for n,(i,label) in enumerate(((0,"增益最小"),(15,"中位附近"),(31,"增益最大"))):
        c=items[i]
        assert c["id"]==dec["selected"][n]
        y=216+n*333
        t(36,y+32,label,27,INK,True)
        t(36,y+76,c["id"][-6:],22,MUTED)
        for k,(key,metric) in enumerate((("f","Δ 512 F1"),("t","Δ SigLIP"))):
            d=c[key]
            t(36,y+128+92*k,metric,20,MUTED)
            t(36,y+167+92*k,f"{d:+.4f}",28,TEAL if d>0 else RUST,True)
        with Image.open(ROOT/c["files"][0]) as sheet:
            y0=sheet.height-336
            for j in range(5):
                x=12+310*j
                im.paste(sheet.crop((x,y0,x+300,y0+300)),(207+j*309,y))
    t(43,1246,"按组合方案相对末段平分的 512 校正 F1 增量排序，固定取第 1、16、32 张。全部图像及两个种子见逐图对照页。",23,MUTED)
    im.save(ROOT/"examples.jpg",quality=96,subsampling=0)

if __name__=="__main__": main()

