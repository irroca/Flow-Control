"""Same-state teacher calls. Base six updates use the unmodified diffusers scheduler."""
from hashlib import sha256
import json
from pathlib import Path
import torch
from phase2.run import guided

OUT=Path("results/phase3")
ROOT=Path("runs/phase3")
CACHE=Path("cache/phase3")
REFRESH=(0,3)

def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False,indent=1)+"\n")
    tmp.replace(path)

def condition(b,z,t):
    return b.pipe.controlnet(hidden_states=torch.cat((z,z)),timestep=t.expand(2),
        joint_attention_kwargs=None,return_dict=False,encoder_hidden_states=b.ctext,
        pooled_projections=b.cpool,controlnet_cond=b.c,conditioning_scale=b.cfg["control"])[0]

def field(b,z,t,r):
    raw=b.pipe.transformer(hidden_states=torch.cat((z,z)),timestep=t.expand(2),joint_attention_kwargs=None,
        return_dict=False,encoder_hidden_states=b.tokens,pooled_projections=b.pooled,
        block_controlnet_hidden_states=r)[0]
    return guided(raw,b.cfg['cfg']),raw

def average(b,z,i,first,carry=None,*,fresh=False,parts=2):
    # FP32 sum and intermediate state. Model calls use the original model dtype.
    h=b.ss[i]-b.ss[i+1]
    total=first.float()
    for j in range(1,parts):
        u=(z.float()-total*(h/parts)).to(z.dtype)
        t=torch.tensor((b.ss[i]-h*j/parts)*1000,device=z.device,dtype=torch.float32)
        r=condition(b,u,t) if fresh else carry
        total=total+field(b,u,t,r)[0].float()
    return total/parts

def decode(b,z):
    pipe=b.pipe
    rgb=pipe.vae.decode(z/pipe.vae.config.scaling_factor+pipe.vae.config.shift_factor,return_dict=False)[0]
    im=pipe.image_processor.postprocess(rgb,output_type="pil")[0]
    if not torch.isfinite(rgb).all():
        raise ValueError("nonfinite pixels")
    return im

def rgb_hash(im):
    return sha256(im.tobytes()).hexdigest()

