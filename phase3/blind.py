"""Offline paired ratings. Distribute only public/, retaining key.json separately.

python -m phase3.blind build --plan configs/phase3_all.json
python -m phase3.blind summarize --key results/phase3/blind/key.json answers*.json
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from phase3.data import jobs

OUT = Path("results/phase3/blind")
DIMS = ("structure", "text", "appearance")
ARMS = ("conv", "split")


def assign(seed):
    groups = {}
    for case, noise in jobs("test", 2):
        groups.setdefault(case["id"], []).append((case, noise))
    if len(groups) != 32 or any(len(g) != 2 for g in groups.values()):
        raise ValueError("Expected exactly 32 photos with two seeds each")
    rng = random.Random(seed)
    strata = [(rep, arm) for rep in (0, 1) for arm in ARMS] * 8
    rng.shuffle(strata)
    chosen = [(*g[rep], rep, arm) for g, (rep, arm) in zip(groups.values(), strata)]
    rng.shuffle(chosen)
    return chosen


def identifier(items):
    return sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build(plan, seed, out):
    from PIL import Image
    from phase3.score import inputs
    from scripts.edges import edges

    if plan["split"] != "test" or plan["replicas"] != 2 or not set(ARMS) <= set(plan["arms"]):
        raise ValueError("Expected test plan with conv, split and two replicas")
    public = out / "public"
    images = public / "images"
    images.mkdir(parents=True, exist_ok=True)
    items, prompts = [], []
    for i, (case, noise, rep, left) in enumerate(assign(seed)):
        folder = Path("runs/phase3") / plan["name"] / case["id"] / str(noise)
        order = ARMS if left == ARMS[0] else ARMS[::-1]
        rows, pair, source = inputs(folder, case, noise, order)
        hashes = {}
        for suffix, image in zip(("edge", "left", "right"), [Image.fromarray(edges(source)), *pair]):
            # Generate in display order and discard all source metadata.
            thumb = image.resize((512, 512), Image.Resampling.LANCZOS)
            thumb.info.clear()
            dest = images / f"{i}_{suffix}.png"
            thumb.save(dest)
            hashes[suffix] = sha256(dest.read_bytes()).hexdigest()
        items.append(dict(id=case["id"], seed=noise, replica=rep, left=left, right=order[1],
                          source_hashes=[r["image_hash"] for r in rows], files=hashes))
        prompts.append(case["prompt"])
    study = identifier(items)
    key = dict(study=study, random_seed=seed, plan=plan, items=items)
    (out / "key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    payload = json.dumps(dict(study=study, prompts=prompts), ensure_ascii=False).replace("<", r"\u003c")
    (public / "index.html").write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
    print("Share only", public, "| keep private", out / "key.json", "| pairs", len(items))


def summarize(key, exports):
    items = key["items"]
    if len(items) != 32 or identifier(items) != key["study"]:
        raise ValueError("Invalid key")
    sessions, tally = set(), {d: Counter() for d in DIMS}
    for response in exports:
        session = response["session"]
        if not isinstance(session, str) or not re.fullmatch("[0-9a-f]{32}", session) or session in sessions:
            raise ValueError("Invalid or repeated anonymous session. Supply one export per session.")
        sessions.add(session)
        votes = response["votes"]
        if response["study"] != key["study"] or not isinstance(votes, list) or len(votes) != len(items):
            raise ValueError("Mismatched study or item count")
        for vote, item in zip(votes, items):
            if not isinstance(vote, dict) or set(vote).difference(DIMS):
                raise ValueError("Unknown rating dimension")
            for dim in DIMS:
                choice = vote.get(dim, "unanswered")
                if dim in vote and choice not in ("left", "right", "tie", "skip"):
                    raise ValueError(f"Unknown rating {choice}")
                result = item[choice] if choice in ("left", "right") else choice
                tally[dim][result] += 1
    if not sessions:
        raise ValueError("No responses")
    return dict(study=key["study"], sessions=len(sessions), photos=len(items),
                counts={dim: {k: c[k] for k in (*ARMS, "tie", "skip", "unanswered")}
                        for dim, c in tally.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    make = commands.add_parser("build")
    make.add_argument("--plan", type=Path, default=Path("configs/phase3_all.json"))
    make.add_argument("--seed", type=int, default=20261213)
    make.add_argument("--out", type=Path, default=OUT)
    report = commands.add_parser("summarize")
    report.add_argument("--key", type=Path, default=OUT / "key.json")
    report.add_argument("answers", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "build":
        build(json.loads(args.plan.read_bytes()), args.seed, args.out)
    else:
        counts = summarize(json.loads(args.key.read_bytes()), [json.loads(p.read_bytes()) for p in args.answers])
        print(json.dumps(counts, indent=2))


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>图像对照评审</title><style>
*{box-sizing:border-box}body{margin:0;background:#f7f7f3;color:#152c32;font:15px/1.5 system-ui,sans-serif}
main{max-width:1240px;margin:auto;padding:18px}h1,p,figure{margin:0}h1{font-size:23px}
header,nav,.vote,footer{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
progress{width:100%;accent-color:#086a61;height:10px}small,#status,footer{color:#4c6669;font-size:13px}
#prompt{font-size:18px;padding-top:7px}.images{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:10px 0}
img{width:100%;display:block;aspect-ratio:1;border-radius:7px;background:#dde4e3}
figcaption{text-align:center;font-weight:600;margin-bottom:4px}
.vote{padding:7px 0;border-top:1px solid #d7dfdc}.vote span{flex:1;min-width:215px}
.vote small{margin-left:10px}button,.file{color:inherit;background:white;border:1px solid #c5ceca;border-radius:7px;padding:8px 14px;cursor:pointer;font:inherit}
button[aria-pressed=true],#export{color:white;background:#12665c;border-color:#12665c}
.vote button{min-width:68px}button:disabled{opacity:.45;cursor:default}nav{margin:15px 0}
button:hover,.file:hover{border-color:#12665c}#status{min-height:22px}#import{display:none}
@media(max-width:740px){main{padding:12px}.images{grid-template-columns:repeat(2,1fr);gap:6px}
figure:nth-child(2){grid-area:1/1/2/3;width:46%;margin:auto}.vote span{flex-basis:100%}
.vote button{flex:1;min-width:0;padding:7px 5px}.vote small{display:block;margin:0}nav button{padding:7px 8px}}
</style></head><body>
<main><header><h1>图像对照评审</h1><span id="progress"></span></header><progress id="bar"></progress>
<p id="prompt" lang="en"></p><small>英文描述针对原始照片，边缘图可能经过裁剪。请分别判断三个维度，无法判断时可跳过。</small>
<div class="images"><figure><figcaption>左图</figcaption><img id="left" alt="左图"></figure>
<figure><figcaption>参考边缘</figcaption><img id="edge" alt="参考边缘"></figure>
<figure><figcaption>右图</figcaption><img id="right" alt="右图"></figure></div>
<div id="votes"></div>
<nav><button id="prev">上一组</button><button id="pending">下一组未完成</button>
<button id="next">下一组</button><button id="export">导出匿名 JSON</button></nav>
<p id="status" role="status"></p>
<footer>答案仅保存在本机浏览器。换设备或移动文件夹前请先导出，导入可继续作答。
<label class="file">导入已有答案<input id="import" type="file" accept=".json"></label></footer>
</main>
<script>
const form=__DATA__, n=form.prompts.length, $=id=>document.getElementById(id);
const key="rating-"+form.study, dims={structure:["结构遵循","物体位置、形状和轮廓与边缘图的一致程度"],
 text:["文本符合","主体、属性、动作和场景与英文描述的一致程度"],
 appearance:["整体观感","细节自然度、画面完整性和可见瑕疵"]};
const choices={left:"左图",tie:"平局",right:"右图",skip:"跳过"};
const session=Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,"0")).join("");
let data={study:form.study,session,votes:Array.from({length:n},()=>({})),index:0},loaded=0,version=0;
function valid(x){
 return x.study===form.study && /^[0-9a-f]{32}$/.test(x.session) && Number.isInteger(x.index) && x.index>=0 && x.index<n &&
 Array.isArray(x.votes)&&x.votes.length===n&&x.votes.every(v=>v&&typeof v==="object"&&!Array.isArray(v)&&
 Object.entries(v).every(([d,q])=>Object.hasOwn(dims,d)&&Object.hasOwn(choices,q)));
}
try{const old=JSON.parse(localStorage.getItem(key));if(old&&valid(old))data=old}catch{}
function save(){
 try{localStorage.setItem(key,JSON.stringify(data));$("status").textContent="已在本机保存。"}
 catch{$("status").textContent="浏览器未开启本地存储，请及时导出答案。"}
}
function complete(v){return Object.keys(dims).every(d=>Object.hasOwn(v,d))}
function update(){
 const done=data.votes.filter(complete).length;
 $("bar").max=n;$("bar").value=done;
 $("progress").textContent="第 "+(data.index+1)+" / "+n+" 组　已完成 "+done+" 组";
 $("prev").disabled=!data.index;$("next").disabled=data.index===n-1;$("pending").disabled=done===n;
 for(const b of document.querySelectorAll(".vote button")){
 b.disabled=loaded!==3;
 b.setAttribute("aria-pressed",data.votes[data.index][b.dataset.dim]===b.dataset.value);
 }
}
for(const [dim,[name,hint]] of Object.entries(dims)){
 const line=document.createElement("div");line.className="vote";
 const title=document.createElement("span");title.textContent=name;
 const detail=document.createElement("small");detail.textContent=hint;title.append(detail);line.append(title);
 for(const [q,label] of Object.entries(choices)){
 const b=document.createElement("button");b.textContent=label;b.dataset.dim=dim;b.dataset.value=q;
 b.onclick=()=>{const v=data.votes[data.index];if(v[dim]===q)delete v[dim];else v[dim]=q;save();update();
 if(data.votes.every(complete))$("status").textContent="全部完成，请导出匿名 JSON。"};
 line.append(b);
 }
 $("votes").append(line);
}
function show(i){
 data.index=i;const turn=++version;loaded=0;
 $("prompt").textContent=form.prompts[i];update();
 for(const side of ["edge","left","right"]){
 const im=new Image();im.id=side;im.alt=$(side).alt;$(side).replaceWith(im);
 im.onload=()=>{if(version===turn){loaded++;update()}};
 im.onerror=()=>{if(version===turn)$("status").textContent="图片缺失，请检查 images 文件夹。"};
 im.src="images/"+i+"_"+side+".png";
 }
}
function go(i){show(i);save()}
$("prev").onclick=()=>go(data.index-1);$("next").onclick=()=>go(data.index+1);
$("pending").onclick=()=>{for(let step=1;step<=n;step++){let i=(data.index+step)%n;if(!complete(data.votes[i])){go(i);break}}};
$("export").onclick=()=>{
 const a=document.createElement("a"), url=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:"application/json"}));
 a.href=url;a.download="answers-"+data.session+".json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
$("import").onchange=async e=>{
 try{const x=JSON.parse(await e.target.files[0].text());if(!valid(x))throw Error();
 if(data.votes.some(v=>Object.keys(v).length)&&!confirm("导入会替换当前进度，是否继续？"))return;
 data=x;go(data.index)}catch{$("status").textContent="无法导入，请选择本次评审导出的 JSON。"}finally{e.target.value=""}
};
show(data.index);
</script></body></html>"""

if __name__ == "__main__":
    main()
