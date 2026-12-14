"""Render the paired forest plot and deterministically selected images from a completed gallery."""
import argparse
import csv
from pathlib import Path
import os
from functools import lru_cache
from PIL import Image, ImageFont, ImageDraw

TEAL='#04665F'; BLUE='#294A77'; RUST='#9F4626'; MUTED='#536870'
INK='#132F36'; BACK='#F8F8F4'; LIGHT='#DFE6E3'; WHITE='#FFFFFF'
PAIRS=[('front-back_eq','前两步 − 末两步（等积分）'),('front-back','前两步 − 末两步（等倍率）'),
       ('front-mid_eq','前两步 − 中段（等积分）'),('front-off','前两步 − 无控制'),
       ('front-full','前两步 − 全程控制'),('hold-spread','复用 − 跳过（第 1、4 步）'),
       ('hold-front','复用 − 前两步'),('hold-full','复用 − 全程控制')]
@lru_cache(None)
def font(size,bold=False):
    name='Medium' if bold else 'Light'
    file=os.environ.get('FLOW_CJK_FONT',f'/System/Library/Fonts/STHeiti {name}.ttc')
    return ImageFont.truetype(file,size)

def figure(size):
    im=Image.new('RGB',size,BACK)
    draw=ImageDraw.Draw(im)
    def label(x,y,s,n=28,color=INK,bold=False,anchor='lm'):
        draw.text((x,y),str(s),fill=color,font=font(n,bold),anchor=anchor)
    return im,draw,label

def read(out,table,split):
    with (out/(table+'.csv')).open() as f: return [r for r in csv.DictReader(f) if r['split']==split]

def forest(out,split):
    rows=read(out,'contrasts',split)
    values={(r['contrast'],r['metric']):r for r in rows if r['group']=='all'}
    count=rows[0]['n']
    dataset='测试集' if split=='test' else '开发集'
    im,d,t=figure((1920,1100))
    t(66,63,'控制放在哪两步，结构和文本各改变多少？',49,INK,True)
    t(68,132,f'SD3.5 Medium   /   {dataset} {count} 张照片   /   同一张图用相同噪声   /   六步 Euler   /   95% 配对重采样区间',27,MUTED)
    d.line((68,181,1850,181),fill=INK,width=2)
    t(68,230,'策略差值（前项减后项）',29,INK,True)
    t(985,230,'结构胜图',25,MUTED,False,'mm')
    for j,(metric,name,color) in enumerate([('net_f1','校正边缘 F1',TEAL),('siglip','SigLIP 余弦',BLUE)]):
        center=[666,1360][j]
        m=max(abs(float(values[a,metric][k])) for a,_ in PAIRS for k in ('low','high'))
        step=(.05,.01)[j]
        lim=(int(m/step)+1)*step
        span=[214,224][j]
        t(center,230,name,29,color,True,'mm')
        for sign in [-1,0,1]:
            x=center+span*sign
            t(x,278,'0' if not sign else f'{sign*lim:+.2f}',22,MUTED,False,'mm')
        for i,(pair,description) in enumerate(PAIRS):
            y=344+i*78
            if j==0:
                if i==0: d.rectangle((54,y-37,1865,y+37),fill='#E2F0E8')
                t(68,y,description,25,INK,i==0)
                t(985,y,values[pair,metric]['wins']+' / '+count,24,MUTED,False,'mm')
                d.line((67,y+39,1850,y+39),fill=LIGHT,width=1)
            r=values[pair,metric]
            lo,mu,hi=(float(r[k]) for k in ['low','delta','high'])
            a,b,c=(center+x*span/lim for x in (lo,mu,hi))
            for x in (center-span,center+span,center):
                d.line((x,y-38,x,y+38),fill='#9EACAC' if x==center else LIGHT,width=2)
            d.line((a,y,c,y),fill=color,width=4)
            for x in (a,c): d.line((x,y-8,x,y+8),fill=color,width=3)
            d.ellipse((b-8,y-8,b+8,y+8),fill=color)
            if j: t(1836,y,f'{mu:+.4f}',26,color,True,'rm')
            else: t(b,y-22,f'{mu:+.4f}',21,color,True,'mm')
    t(68,984,'首行为预设主对照。点表示均差，横线表示按照片重采样 10,000 次所得的区间。结构胜图按校正 F1 严格大于对照计数。',24,MUTED)
    t(68,1037,'等积分配平控制倍率与噪声步幅乘积之和。复用与跳过都只在第 1、4 步调用控制网络。两栏刻度不同。',24,MUTED)
    im.save(out/'paired.png')

def examples(out,split):
    cases=sorted(read(out,'per_image',split),key=lambda r:float(r['front-back_eq_net_f1']))
    im,d,t=figure((1800,1544))
    t(54,62,'同一控制图下的退化、典型与改善样本',45,INK,True)
    t(55,123,'按前两步相对等积分末两步的校正 F1 增量排序，分别取最小值、下中位数和最大值。复用列仅作参照。',25,MUTED)
    arms=['control','back_eq','front','hold']
    for j,label in enumerate(['输入边缘','末两步（等积分）','前两步','第 1、4 步刷新并复用']):
        t(410+380*j,194,label,28,INK,True,'mm')
    for i,(r,name) in enumerate(zip([cases[0],cases[(len(cases)-1)//2],cases[-1]],['退化最大','中位附近','改善最大'])):
        y=236+i*418
        folder=out/'thumbs'/r['id']/r['seed']
        t(46,y+52,name,29,INK,True)
        t(46,y+106,'校正 F1',22,MUTED)
        score=float(r['front-back_eq_net_f1'])
        t(46,y+149,f'{score:+.4f}',32,TEAL if score>0 else RUST,True)
        t(46,y+225,'SigLIP',22,MUTED)
        text=float(r['front-back_eq_siglip'])
        t(46,y+267,f'{text:+.4f}',29,TEAL if text>0 else RUST,True)
        t(46,y+340,'ID '+str(int(r['id'][4:])),20,MUTED)
        for j,arm in enumerate(arms):
            with Image.open(folder/(arm+('.png' if j==0 else '.jpg'))) as thumb:
                im.paste(thumb.convert('RGB').resize((364,364),Image.Resampling.LANCZOS),(230+380*j,y))
    t(52,1500,'Δ 为同一张照片的前两步分数减等积分末两步分数。缩略图仅供定位，分数均在原图上计算。',24,MUTED)
    im.save(out/'examples.jpg',quality=94,subsampling=0)


def cache_case(out):
    """Pick the maximum hold-full improvement, fixed from the full test ranking."""
    rows=read(out,'per_image','test')
    case=max(rows,key=lambda r:float(r['hold-full_net_f1']))
    assert case['id']=='coco000000079408', 'Review the caption before using with other data'
    base=out/'thumbs'/case['id']/case['seed']
    values={r['arm']:r for r in read(out,'rows','test') if r['id']==case['id']}
    small={(r['arm'],r['size']):r for r in read(out,'coarse/per_image','test') if r['id']==case['id']}
    c=next(r for r in read(out,'contrasts','test') if r['group']=='all' and r['contrast']=='hold-full' and r['metric']=='net_f1')
    deltas=[('1024',c)]+[(r['size'],r) for r in read(out,'coarse/contrasts','test')
                          if r['group']=='all' and r['contrast']=='hold-full' and r['metric']=='net_f1']
    im,d,t=figure((1780,1166))
    t(62,62,'边缘分数涨得最多的那张图，路牌还认得出来吗？',45,INK,True)
    t(65,122,'测试集 304 张，按复用相对全程控制的原尺寸校正 F1 增量选最大值。COCO 79408，提示词要求森林旁的红色停车标志。',25,MUTED)
    for j,(a,title) in enumerate([('control','控制图'),('front','仅前两步'),('full','全程刷新'),('hold','第 1、4 步刷新并复用')]):
        x=64+j*420
        t(x+192,191,title,28,TEAL if j==3 else INK,True,'mm')
        with Image.open(base/(a+('.png' if not j else '.jpg'))) as thumb:
            im.paste(thumb.convert('RGB'),(x,224))
        for k,label in enumerate(['1024 校正 F1','512 校正 F1','SigLIP 余弦']):
            if j==0:
                t(x+192,649+k*44,label,25,MUTED,False,'mm')
            else:
                value=[values[a]['net_f1'],small[a,'512']['net_f1'],values[a]['siglip']][k]
                t(x+192,649+k*44,f'{float(value):.4f}',27,TEAL if j==3 else INK,True,'mm')
    d.line((64,784,1712,784),fill=LIGHT,width=3)
    t(65,833,'全部 304 张的配对结果',32,INK,True)
    t(65,892,'复用减全程的校正 F1 均差',26,TEAL,True)
    t(65,937,'横线为 95% 配对重采样区间。',23,MUTED)
    t(65,979,'每个尺寸都对两张 RGB 图重新取边。',23,MUTED)
    t(65,1021,'256 的匹配容差折合原图 4 像素。',23,MUTED)
    for j,(size,r) in enumerate(deltas):
        y=855+75*j
        t(704,y,size+' px',25,INK,True,'rm')
        lo,mu,hi=[float(r[key]) for key in ('low','delta','high')]
        a,b,c=(752+v*16800 for v in (lo,mu,hi))
        d.line((752,y,1310,y),fill=LIGHT,width=2)
        d.line((752,y-32,752,y+32),fill=MUTED,width=2)
        d.line((a,y,c,y),fill=TEAL,width=4)
        for x in (a,c): d.line((x,y-9,x,y+9),fill=TEAL,width=3)
        d.ellipse((b-9,y-9,b+9,y+9),fill=TEAL)
        t(1342,y,f'{mu:+.4f}  [{lo:+.4f}, {hi:+.4f}]',23,TEAL,True)
    t(64,1111,'路牌上的字母和牌面轮廓在复用图中都难以辨认。边缘重合、文字可读性与物体身份需要分别验证。',26,RUST,True)
    im.save(out/'cache_case.png')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev',action='store_true')
    args=p.parse_args()
    out=Path('results/phase2-dev' if args.dev else 'results/phase2')
    split='dev' if args.dev else 'test'
    forest(out,split)
    examples(out,split)
    if not args.dev: cache_case(out)
