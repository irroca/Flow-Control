"""Render paper figures from locked historical data and checked P0 contrasts (Chinese font required)."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from phase2.figures import font
from phase4.recheck import table, ROOT

DEST = ROOT / "figures"
TEAL = "#007C71"
BLUE = "#315CA1"
INK = "#183047"
GRAY = "#546C7E"
ORANGE = "#BA512F"
MIST = "#EEF5F4"
LINE = "#CFDCDC"
WHITE = "#FFFFFF"


def canvas(width,height):
    im = Image.new("RGB",(width,height),WHITE)
    draw = ImageDraw.Draw(im)
    def t(x,y,txt,size=29,col=INK,bold=False,anchor="lm"):
        draw.text((x,y),txt,font=font(size,bold),fill=col,anchor=anchor)
    return im, draw, t


def positions():
    probe = table(Path("results/phase3/probe_report/steps.csv"))
    scan = {r["arm"]: r for r in table(Path("results/phase3/positions/means.csv"))}
    im,d,t = canvas(1790,560)
    for j,(lab,c,key) in enumerate([("同状态端点差 · RMS",ORANGE,"joint"),("成图结构变化 · ΔF1",TEAL,"net_512"),
                                    ("成图文本变化 · Δ余弦",BLUE,"siglip")]):
        left = 30 + 598*j
        t(left,44,lab,34,INK,True)
        if j==0: v = [float(r["joint"]) for r in probe]
        else: v = [float(scan[f"step{i}"][key])-float(scan["hold"][key]) for i in range(1,7)]
        for i,x in enumerate(v):
            y = 123+i*74
            t(left,y,f"第 {i+1} 步",26,GRAY)
            x0 = left+109
            width = round(277*x/.041)
            if abs(width)<2: width=2 if x>=0 else -2
            d.rectangle([min(x0,x0+width),y-17,max(x0,x0+width),y+17],
                        fill=c if x==max(v) else ["#E9BDAA","#A8D5CA","#B8CBE6"][j])
            t(left+525,y,f"{x:.5f}" if j==0 else f"{x:+.5f}",29,c if x==max(v) else INK,x==max(v),"rm")
    im.save(DEST/"positions.png")


def grid():
    arm = json.loads((ROOT/"trace/coco000000134722_110721.json").read_bytes())["arms"]
    im,d,t=canvas(1800,514)
    t(16,38,"从噪声到图像",31,INK,True)
    t(340,38,"σ = 1",29,GRAY)
    t(1755,38,"σ = 0",29,GRAY,False,"rm")
    for col,(lab,color) in enumerate([("刷新控制",TEAL),("复用残差",BLUE),("速度修正",ORANGE)]):
        x = 672 + col*240
        d.ellipse((x-12,26,x+12,50),fill=color)
        t(x+28,38,lab,27,INK)
    for i,(a,title) in enumerate([("full","默认 · hold"),("split","末段平分 · split"),("move","前移并修正")]):
        y=146+i*142
        ss=arm[a]["sigmas"]
        t(16,y,title,33,INK,True)
        xx=[round(340+1410*(1-s)) for s in ss]
        d.line([xx[0],y,xx[-1],y],fill="#9BAFB5",width=5)
        for j,x in enumerate(xx):
            if j==6:
                d.line((x,y-14,x,y+14),width=4,fill=GRAY)
                continue
            color=TEAL if j in (0,3+int(i==2)) else ORANGE if i==2 and j==5 else BLUE
            if i==2 and j==5:
                d.line([x,y,xx[-1],y],fill="#E8B29E",width=8)
                t((x+xx[-1])/2,y-36,"末段一步跨过 0.43223",26,ORANGE,True,"mm")
            d.ellipse((x-12,y-12,x+12,y+12),fill=color)
            if i==2 and j==1:
                t(x,y-47,f"{ss[j]:.5f}",25,TEAL,True,"mm")
            else:
                t(x,y+47,"1" if j==0 else f"{ss[j]:.5f}",24,GRAY,False,"mm")
    im.save(DEST/"grid.png")


def forest():
    paired = {(r["arm_a"],r["arm_b"],r["metric"]):r for r in table(ROOT/"paired.csv")}
    lines = [("move_conv","split","组合 − 平分"),("move","split","移位 − 平分"),
             ("move_conv","move","组合 − 移位"),("move_conv","full","组合 − 全控制")]
    im,d,t = canvas(1790,488)
    d.rectangle((0,119,1790,204),fill=MIST)
    t(17,40,"六步方案",30,INK,True)
    for j,(metric,label,c) in enumerate([("net_512","512 校正边缘 F1",TEAL),("siglip","SigLIP 余弦",BLUE)]):
        left=370+712*j
        length=462
        t(left+length/2,38,label,32,c,True,"mm")
        vals=[[float(paired[(a,b,metric)][k]) for k in ("low","delta","high")] for a,b,_ in lines]
        step=(.01,.002)[j]
        lo=min(-step * (1 if not j else 3),np.floor(np.min(vals)/step)*step)
        hi=np.ceil(np.max(vals)/step)*step
        px=lambda x:left+length*(x-lo)/(hi-lo)
        for x in (lo,0,hi):
            t(px(x),92,"0" if x==0 else f"{x:+.3f}",23,GRAY,False,"mm")
            d.line((px(x),120,px(x),470),fill=GRAY if x==0 else LINE,width=2)
        for i,(a,b,lab) in enumerate(lines):
            y=162+i*88
            if not j:t(17,y,lab,31,INK,i==0)
            low,m,high=vals[i]
            d.line((px(low),y,px(high),y),fill=c,width=6)
            for x in (px(low),px(high)): d.line([x,y-11,x,y+11],fill=c,width=4)
            x=px(m)
            d.ellipse([x-10,y-10,x+10,y+10],fill=c)
            t(left+635,y,f"{m:+.5f}",30,c,True,"rm")
    im.save(DEST/"forest.png")


def examples(ref=False):
    rec=json.loads((ROOT/"sensitivity.json").read_bytes())["reference" if ref else "main"]["examples"]
    labels=["输入边缘","末段平分","仅移位","移位＋修正","30 步全控制" if ref else "六步全控制"]
    im,d,t=canvas(1820,1210)
    for j,lab in enumerate(labels):
        t(391+j*313,38,lab,31,TEAL if j==3 else INK,True,"mm")
    for i,r in enumerate(rec):
        y=83+381*i
        t(10,y+33,"第 "+str(r["rank"])+" 张",32,INK,True)
        t(10,y+96,r["id"][-6:],28,GRAY)
        t(10,y+144,"种子 "+str(r["seed"]),24,GRAY)
        for j,(key,label) in enumerate([(0,"F1"),(1,"文本")]):
            value=r["photo_delta"][key]
            t(10,y+214+j*52,f"{label} {value:+.4f}",27,TEAL if value>0 else ORANGE,True)
        with Image.open(ROOT/"sheets"/(r["id"]+"_"+str(r["seed"])+".jpg")) as sheet:
            for j,col in enumerate([0,1,2,3,5 if ref else 4]):
                x=12+310*col
                top=sheet.height-336
                im.paste(sheet.crop([x,top,x+300,top+300]),(241+313*j,y))
            if ref: assert sheet.width==1874
        p=r["prompt"]
        if len(p)>99: p=p[:96]+"..."
        t(242,y+331,p,24,GRAY)
    im.save(DEST/("reference.jpg" if ref else "examples.jpg"),quality=95,subsampling=0)


def scatter():
    imgs = {(r["id"],r["arm"]): r for r in table(ROOT/"per_image.csv")}
    names = [c["id"] for c in json.loads(Path("data/phase4/cases.json").read_bytes())]
    delta = np.array([[float(imgs[n,"move_conv"][k])-float(imgs[n,"split"][k])
                       for k in ("net_512","siglip")] for n in names])
    im,d,t=canvas(1770,765)
    left,right,top,base=160,1200,75,660
    t(left,25,"Δ SigLIP 余弦",28,GRAY,True)
    t(right,730,"Δ 512 校正 F1",28,GRAY,True,"rm")
    bounds=[]
    for j,step in [(0,.05),(1,.02)]:
        lo = min(-step,np.floor(delta[:,j].min()/step)*step)
        hi = max(step,np.ceil(delta[:,j].max()/step)*step)
        bounds.append((lo,hi))
        coords=lambda x: (left+(x-lo)/(hi-lo)*(right-left) if j==0 else base-(x-lo)/(hi-lo)*(base-top))
        for x in np.arange(lo,hi+step*.25,step):
            z=coords(x)
            line=(z,top,z,base) if j==0 else (left,z,right,z)
            d.line(line,fill=GRAY if abs(x)<1e-8 else LINE,width=3 if abs(x)<1e-8 else 2)
            t(z if not j else left-24,base+32 if not j else z,
              "0" if abs(x)<1e-8 else f"{x:+.2f}",24,GRAY,False,"mm" if not j else "rm")
    colors=[TEAL,BLUE,"#C98928",ORANGE,GRAY]
    labs=["两项提高","仅结构提高、文本下降","仅文本提高、结构下降","两项下降","至少一项持平"]
    hist=[0]*5
    for u,v in delta:
        x=left+(u-bounds[0][0])/(bounds[0][1]-bounds[0][0])*(right-left)
        y=base-(v-bounds[1][0])/(bounds[1][1]-bounds[1][0])*(base-top)
        cls=4 if u*v==0 else int(u<0)*2+int(v<0)
        hist[cls]+=1
        d.ellipse((x-7,y-7,x+7,y+7),fill=colors[cls],outline=WHITE,width=1)
    t(1286,99,"200 张照片",39,INK,True)
    for j,c in enumerate(colors):
        y=214+99*j
        d.ellipse((1284,y-9,1302,y+9),fill=c)
        t(1322,y,labs[j],27,INK)
        t(1746,y,str(hist[j]),35,c,True,"rm")
    im.save(DEST/"scatter.png")


def gap_chart():
    data=json.loads((ROOT/"decision.json").read_bytes())["ref30_gap_recovery"]
    im,d,t=canvas(1770,475)
    start,end=334,1630
    t(start,42,"末段平分  ·  0%",30,GRAY,True,"mm")
    t(end,42,"30 步  ·  100%",28,GRAY,True,"mm")
    for j,(key,lab,col) in enumerate([("net_512","512 校正 F1",TEAL),("siglip","SigLIP 余弦",BLUE)]):
        v=data[key]
        y=153+199*j
        t(6,y,lab,35,INK,True)
        x=lambda k:start+(end-start)*v[k]
        d.line([start,y,end,y],fill="#DDE6E8",width=15)
        d.line([start,y,x("ratio"),y],fill=col,width=15)
        d.line([x("low"),y+42,x("high"),y+42],fill=col,width=3)
        for k in ("low","high"):
            d.line([x(k),y+33,x(k),y+51],fill=col,width=3)
            t(x(k),y+78,f"{v[k]:.1%}",26,GRAY,False,"mm")
        mid=x("ratio")
        d.ellipse([mid-17,y-17,mid+17,y+17],fill=col)
        t(mid,y-49,f"{v['ratio']:.1%}",43,col,True,"mm")
    im.save(DEST/"gaps.png")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--design",action="store_true")
    args=ap.parse_args()
    DEST.mkdir(exist_ok=True)
    positions()
    grid()
    if not args.design:
        forest()
        scatter()
        examples()
        examples(True)
        gap_chart()
