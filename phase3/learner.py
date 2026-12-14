"""A correction to the *guided* velocity, once at the fifth Euler update."""
import json
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file

TRAIN=Path("results/phase3/train")
CONFIG=Path("configs/phase3_train.json")
KEYS=("z","v","pos","prev","control")

def features(x):
    # This is the entire inference interface. A teacher velocity cannot be a feature.
    z,v,pos,prev,c=(x[k].float() for k in KEYS)
    return torch.cat((z,v,v-pos,v-prev,c),dim=1)

def residual(x,target):
    return x[target].float()-x["v"].float()

class Residual(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.block=nn.Sequential(nn.Conv2d(w,w,3,padding=1), nn.SiLU(), nn.Conv2d(w,w,3,padding=1))
    def forward(self,x):
        return x+self.block(x)

class Head(nn.Module):
    def __init__(self,kind,width=48):
        super().__init__()
        self.kind=kind
        self.register_buffer("scale",torch.ones(1,80,1,1))
        self.register_buffer("out_scale",torch.ones(1,16,1,1))
        if kind=="scalar":
            self.coeff=nn.Parameter(torch.zeros(5))
        elif kind in ("point","spatial"):
            if kind=="point":
                layers=[nn.Conv2d(80,16,1)]
            else:
                layers=[nn.Conv2d(80,width,1),nn.SiLU(),Residual(width),Residual(width),
                        nn.SiLU(),nn.Conv2d(width,16,1)]
            nn.init.zeros_(layers[-1].weight)
            nn.init.zeros_(layers[-1].bias)
            self.net=nn.Sequential(*layers)
        else:
            raise ValueError(kind)

    def forward(self,f):
        if self.kind=="scalar":
            return (f.unflatten(1,(5,16))*self.coeff.view(1,5,1,1,1)).sum(1)
        return self.net(f/self.scale)*self.out_scale

def correct(head,x):
    return x["v"].float()+head(features(x))

def load_head(arm,device="cpu"):
    import hashlib
    path=TRAIN/(arm+".safetensors")
    doc=json.loads(path.with_suffix(".json").read_bytes())
    if doc["arm"]!=arm or hashlib.sha256(path.read_bytes()).hexdigest()!=doc["weights_sha256"]:
        raise ValueError(f"Unexpected weights for {arm}")
    net=Head(doc["kind"],doc["width"])
    net.load_state_dict(load_file(str(path)))
    return net.eval().requires_grad_(False).to(device)

