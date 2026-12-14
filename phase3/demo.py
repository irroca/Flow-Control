"""Single-image sampling. No trajectory cache, teacher, captions file or reference image set required."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import cv2
import torch
from phase2.encode import key
from phase2.intervene import encode
from phase2.run import Block,model
from phase3.collect import prefix,finish
from phase3.learner import TRAIN,correct,load_head
from phase3.core import digest,rgb_hash,write_json

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path,required=True,help="RGB photograph used to derive Canny edges")
    parser.add_argument("--prompt",required=True)
    parser.add_argument("--seed",type=int,default=93869)
    parser.add_argument("--arm",choices=("hold","split","conv","linear","point","cache","move","move_conv"),default="conv")
    parser.add_argument("--out",type=Path,required=True,help="New directory for the PNG files and JSON record")
    args=parser.parse_args()
    if not (args.image.is_file() and args.prompt.strip() and 0<=args.seed<2**32):
        parser.error("Need an image, a non-empty caption and a nonnegative 32-bit seed")
    if args.out.exists(): parser.error("Choose a new output directory")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg=json.loads(Path("configs/phase2.json").read_bytes())
    case=dict(id="custom",image=str(args.image),sha256=digest(args.image),prompt=args.prompt)
    key(args.prompt).parent.mkdir(exist_ok=True,parents=True)
    encode([(case,args.seed,p) for p in dict.fromkeys([args.prompt,cfg["negative"]])])
    gc.collect()
    torch.cuda.empty_cache()
    headname="conv" if args.arm=="move_conv" else args.arm
    head=None if args.arm in ("hold","split","move") else load_head(headname,device="cuda")
    pipe=model()
    b=Block(pipe,cfg,case,args.seed)
    counts=Counter()
    def hook(label):
        def record(*unused): counts[label]+=1
        return record
    hooks=[pipe.controlnet.register_forward_pre_hook(hook("control")),
           pipe.transformer.register_forward_pre_hook(hook("dit"))]
    if head is not None: hooks.append(head.register_forward_pre_hook(hook("head")))
    try:
        if args.arm in ("move","move_conv"):
            from phase3.relocate import sample
            image,_=sample(b,args.arm,head)
        else:
            x,carry=prefix(b)
            v=correct(head,x) if head is not None else x["v"]
            image=finish(b,x["z"],v,carry,split=args.arm=="split")
    finally:
        for h in hooks: h.remove()
    if counts!=Counter(control=2,dit=6,head=int(head is not None)): raise RuntimeError(dict(counts))
    args.out.mkdir(parents=True,exist_ok=False)
    image.save(args.out/"result.png")
    b.control.save(args.out/"control.png")
    meta=dict(arm=args.arm,seed=args.seed,image_hash=rgb_hash(image),source_sha256=case["sha256"],
       prompt=args.prompt,calls=dict(counts),**b.hashes,
       weights_sha256=digest(TRAIN/(headname+".safetensors")) if head is not None else None)
    write_json(args.out/"sample.json",meta)
    print(args.out,meta)

if __name__=="__main__": main()

