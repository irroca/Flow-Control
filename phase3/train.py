"""Offline supervised correction with training-only normalization and untouched test images."""
import json, os, time
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from phase3.learner import Head, TRAIN, CONFIG, features, residual, load_head
from phase3.core import CACHE, digest, write_json
from phase3.collect import version
from phase3.data import jobs, load

def dataset(split,target,tag):
    if split not in ("train","val"): raise ValueError(split)
    inp,lab,source=[],[],[]
    for c,seed in jobs(split):
        p=CACHE/split/c["id"]
        d=json.loads((p/"metadata.json").read_bytes())
        path=p/"step.safetensors"
        assert (d["id"],d["split"],d["seed"],d["version"],d["sha256"])==(c["id"],split,seed,tag,digest(path))
        x=load_file(str(path))
        inp.append(features(x))
        lab.append(residual(x,target))
        source.append(dict(id=c["id"],seed=seed,sha256=d["sha256"]))
    return torch.cat(inp).cuda(),torch.cat(lab).cuda(),source

@torch.no_grad()
def least_squares(net,x,y):
    # Exact unregularized least squares in double precision, with shared scalar
    # coefficients (no intercept) or a full affine map across latent channels.
    if net.kind=="scalar":
        a=x.unflatten(1,(5,16)).transpose(0,1).reshape(5,-1).double()
        b=y.reshape(1,-1).double()
        net.coeff.copy_(torch.linalg.solve(a@a.T,a@b.T).flatten())
    elif net.kind=="point":
        a=x.transpose(0,1).reshape(80,-1).double()
        a=torch.cat((a,torch.ones_like(a[:1])))
        b=y.transpose(0,1).reshape(16,-1).double()
        beta=torch.linalg.solve(a@a.T,a@b.T).T
        net.net[0].weight.copy_(beta[:,:-1,None,None])
        net.net[0].bias.copy_(beta[:,-1])
    else:
        raise ValueError(net.kind)

def mse(net,x,y):
    return (net(x)-y).square().mean()

def fit(arm,cfg,tag):
    kind,target=cfg["arms"][arm]
    torch.manual_seed(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    x,y,s=dataset("train",target,tag)
    u,w,t=dataset("val",target,tag)
    net=Head(kind,cfg["width"]).cuda()
    path=TRAIN/(arm+".safetensors")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(f"Preserving existing run {path}")
    history=[]
    best=float("inf")
    @torch.no_grad()
    def check(step):
        nonlocal best
        loss=mse(net,u,w).item()
        assert 0<=loss<float("inf")
        train=torch.stack([mse(net,a,b) for a,b in zip(x.chunk(12),y.chunk(12))]).mean().item()
        history.append(dict(step=step,val_mse=loss,train_mse=train))
        if loss<best:
            best=loss
            save_file({k:v.contiguous().cpu() for k,v in net.state_dict().items()},str(path))
        print(arm,step,train,loss,flush=True)
    torch.cuda.synchronize()
    start=time.perf_counter()
    if kind=="spatial":
        net.scale.copy_(x.square().mean((0,2,3),keepdim=True).sqrt().clamp_min(1e-6))
        net.out_scale.copy_(y.square().mean((0,2,3),keepdim=True).sqrt().clamp_min(1e-6))
        opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["steps"],eta_min=cfg["lr"]*.05)
        check(0)
        for i in range(1,cfg["steps"]+1):
            idx=torch.randint(len(x),(cfg["batch"],),device=x.device)
            loss=mse(net,x[idx],y[idx])/history[0]["train_mse"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            schedule.step()
            if i%cfg["every"]==0: check(i)
    else:
        check(0)
        least_squares(net,x,y)
        check(1)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    doc=dict(arm=arm,kind=kind,target=target,width=cfg["width"],weights_sha256=digest(path),
        parameters=sum(p.numel() for p in net.parameters()),config=cfg,version=tag,
        code={str(p):digest(p) for p in [CONFIG,"phase3/learner.py"]},
        train_file_sha256=digest(__file__),sources=dict(train=s,val=t),history=history,
        best_step=min(history,key=lambda r:r["val_mse"])["step"],val_mse_fraction=best/history[0]["val_mse"],
        peak_gib=torch.cuda.max_memory_allocated()/2**30,fit_seconds=elapsed,
        device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    if kind=="scalar": doc["coefficients"]=net.coeff.tolist()
    write_json(path.with_suffix(".json"),doc)
    assert abs(mse(load_head(arm,"cuda"),u,w).item()-best)<1e-8
    print(arm,"best",doc["best_step"],doc["val_mse_fraction"],flush=True)

def main():
    cfg=json.loads(CONFIG.read_bytes())
    tag=version(load()[0])
    TRAIN.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    for i,arm in enumerate(cfg["arms"]):
        if i%int(os.getenv("WORKERS","1"))==int(os.getenv("RANK","0")): fit(arm,cfg,tag)

if __name__=="__main__": main()

