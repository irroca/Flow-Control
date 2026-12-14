"""Plot uncertainty and a non-curated view of fixed-seed examples on the test split."""
from pathlib import Path
import csv,json,math
from PIL import Image
from phase2.figures import figure, INK, TEAL, RUST, MUTED, LIGHT, BLUE
from phase3.data import jobs

OUT=Path("results/phase3/test")

def read(name):
    with (OUT/name).open() as f: return list(csv.DictReader(f))

def paired():
    pairs=[("conv","split","卷积修正 − 末段平分"),("conv","hold","卷积修正 − 原网格复用"),
           ("conv","linear","卷积修正 − 五标量修正"),("conv","point","卷积修正 − 通道仿射"),
           ("conv","cache","卷积修正 − 仅学控制刷新"),("held4","conv","四分步教师 − 卷积修正"),
           ("conv","full","卷积修正 − 六步全控制")]
    src={(r["arm_a"],r["arm_b"],r["metric"]):r for r in read("paired.csv")}
    im,d,t=figure((1870,991))
    t(56,66,"只修正第 5 步，结构与文本怎样变化？",46,INK,True)
    t(57,132,"SD3.5 Medium    /    32 张测试照片    /    每张 2 个种子    /    前项减后项，正值有利于前项",26,MUTED)
    d.line((57,173,1812,173),fill=INK,width=2)
    t(57,221,"同图配对",28,INK,True)
    for i,(_,_,label) in enumerate(pairs):
        y=329+76*i
        if i==0: d.rectangle((46,y-37,1827,y+37),fill="#DFEFE7")
        t(57,y,label,26,INK,i==0)
        d.line((58,y+38,1810,y+38),fill=LIGHT,width=1)
    for key,label,center,color in [("net_512","512 校正 F1",713,TEAL),("siglip","SigLIP 图文余弦",1410,BLUE)]:
        span=240
        mx=max(abs(float(src[a,b,key][x])) for a,b,_ in pairs for x in ("low","high"))
        unit=.005 if key=="net_512" else .001
        lim=math.ceil(mx/unit)*unit
        t(center,221,label,29,color,True,"mm")
        for sign in [-1,0,1]:
            x=center+sign*span
            t(x,268,"0" if sign==0 else f"{lim*sign:+.3f}",21,MUTED,False,"mm")
            d.line((x,292,x,821),fill="#A4B8B4" if not sign else LIGHT,width=2)
        for i,(a,b,_) in enumerate(pairs):
            y=329+76*i
            row=src[a,b,key]
            lo,m,hi=[float(row[k]) for k in ("low","delta","high")]
            l,x,h=[int(center+span*v/lim) for v in (lo,m,hi)]
            d.line((l,y,h,y),fill=color,width=4)
            for u in [l,h]: d.line((u,y-9,u,y+9),fill=color,width=3)
            d.ellipse((x-8,y-8,x+8,y+8),fill=color)
            t(center+378,y,f"{m:+.4f}",26,color,True,"rm")
    t(58,882,"首行为测试前指定的主比较。圆点为平均差，横线为照片内先平均、再按照片重采样 20,000 次的 95% 区间。",24,MUTED)
    t(58,932,"四分步教师需要 9 次主干求值。六步全控制调用 6 次控制网络。其余方法均为 6 次主干、2 次控制。两栏刻度不同。",24,MUTED)
    im.save(OUT/"paired.png")

def examples():
    ids=json.loads((OUT/"decision.json").read_text())["selected"]
    seeds={c["id"]:s for c,s in jobs("test")}
    scores={(r["id"],r["arm"]):r for r in read("per_image.csv")}
    im,d,t=figure((1990,1436))
    t(47,59,"同一预算下的退化、典型与改善样本",45,INK,True)
    t(48,120,"按卷积修正相对末段平分的 512 校正 F1 均差排序，取最小、第 16 和最大。列出两种子均差，图像统一展示第一个种子。",25,MUTED)
    arms=["control","split","conv","held4","full30"]
    for j,label in enumerate(["输入边缘","末段平分 · 6+2","卷积修正 · 6+2","四分步教师 · 9+2","全控制 · 30+30"]):
        t(394+350*j,184,label,25,TEAL if j==2 else INK,True,"mm")
    for i,c in enumerate(ids):
        y=223+370*i
        t(40,y+39,["增益最小","中位附近","增益最大"][i],28,INK,True)
        t(40,y+88,"ID "+c[-6:],20,MUTED)
        for k,(key,label) in enumerate([("net_512","Δ 512 F1"),("siglip","Δ SigLIP")]):
            diff=float(scores[c,"conv"][key])-float(scores[c,"split"][key])
            t(40,y+155+98*k,label,21,MUTED)
            t(40,y+194+98*k,f"{diff:+.4f}",30,TEAL if diff>0 else RUST,True)
        for j,a in enumerate(arms):
            sub="control.png" if not j else f"{seeds[c]}_{a}.jpg"
            with Image.open(OUT/"thumbs"/c/sub) as src:
                im.paste(src.convert("RGB").resize((339,339),Image.Resampling.LANCZOS),(224+350*j,y))
    t(48,1377,"主干与控制调用计数写在列名后。图片是预览，得分取自无损输出。完整对照页可以切换种子和其他方法。",24,MUTED)
    im.save(OUT/"examples.jpg",quality=95,subsampling=0)

if __name__=="__main__": paired(); examples()

