"""One process per GPU. Keep each image/seed block together, randomize treatment order."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from diffusers import SD3ControlNetModel, StableDiffusion3ControlNetPipeline
from scripts.edges import edges, compare
from scripts.grids import default_grid, raw_sigmas, strengths


def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def load_pipe():
    kwargs = dict(local_files_only=True, use_safetensors=True, torch_dtype=torch.float16)
    control = SD3ControlNetModel.from_pretrained('models/control', **kwargs)
    pipe = StableDiffusion3ControlNetPipeline.from_pretrained('models/base', controlnet=control, **kwargs)
    pipe.to('cuda')
    pipe.set_progress_bar_config(disable=True)
    assert pipe.scheduler.config.shift == 3 and not pipe.scheduler.config.use_dynamic_shifting
    assert pipe.text_encoder_3 is not None and pipe.transformer.config.num_layers == 24
    for component in pipe.components.values():
        if isinstance(component,torch.nn.Module):
            component.eval().requires_grad_(False)
    print('Parameters', {k:sum(p.numel() for p in m.parameters()) for k,m in
                          pipe.components.items() if isinstance(m,torch.nn.Module)}, flush=True)
    return pipe


@contextmanager
def instrument(pipe, weights):
    """Keep the upstream pipeline. Only override per-step strength or bypass the control branch."""
    trace = {'control':0, 'dit':0, 'index':0, 'batch':[], 'states':[]}
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    original = pipe.controlnet.forward
    def forward(*args, **kw):
        i = trace['index']
        if i == 0:
            trace['z_control'] = kw['controlnet_cond']
            trace['z_noise'] = kw['hidden_states'][:1]
            start.record()
        trace['index'] += 1
        if weights[i] == 0:
            assert kw['return_dict'] is False
            return (None,)
        trace['control'] += 1
        kw['conditioning_scale'] = weights[i]
        return original(*args, **kw)

    def count_dit(mod, args, kw):
        trace['dit'] += 1
        trace['batch'].append(int(kw['hidden_states'].shape[0]))

    def on_step(pipe, i, t, kwargs):
        # Diffusers Euler creates a fresh tensor for the next state. Keep references, score later.
        trace['states'].append(kwargs['latents'])
        if i == len(weights) - 1:
            stop.record()
        return {}

    hook = pipe.transformer.register_forward_pre_hook(count_dit,with_kwargs=True)
    pipe.controlnet.forward = forward
    try:
        yield trace, on_step, start, stop
    finally:
        hook.remove()
        pipe.controlnet.forward = original


def path_stats(states):
    z = torch.stack(states).float().flatten(1)
    dz = z[1:]-z[:-1]
    norms = dz.norm(dim=1)
    ratio = norms.sum()/(z[-1]-z[0]).norm().clamp(min=1e-9)
    cosine = torch.nn.functional.cosine_similarity(dz[:-1],dz[1:],dim=1)
    if not torch.isfinite(z).all():
        raise FloatingPointError("Nonfinite state in trajectory")
    return dict(path_ratio=ratio.item(), update_norms=norms.tolist(), neighbor_cos=cosine.tolist())


@torch.inference_mode()
def run_one(pipe, cfg, case, seed, arm, control, stock=False):
    size, n = cfg['resolution'], arm['n']
    raw = raw_sigmas(n,arm.get('grid','default'))
    if raw is None:
        pipe.scheduler.set_timesteps(n)
    else:
        pipe.scheduler.set_timesteps(sigmas=raw)
    ss = pipe.scheduler.sigmas.tolist()
    if raw is None:
        np.testing.assert_allclose(ss, default_grid(n),atol=2e-7)
    weights = strengths(ss,arm.get('policy','constant'),cfg['control'])
    # VAE latent_dist.sample() uses the global RNG in Diffusers 0.36.0.
    torch.manual_seed(100000 + seed)
    gen = torch.Generator(device='cuda').manual_seed(seed)
    kw = dict(prompt=case['prompt'], negative_prompt=cfg['negative'], control_image=control,
              height=size, width=size, num_inference_steps=n, sigmas=raw, generator=gen,
              guidance_scale=cfg['cfg'], controlnet_conditioning_scale=cfg['control'])
    if stock:
        return pipe(**kw).images[0]
    with instrument(pipe, weights) as (trace, callback, start, stop):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        image = pipe(**kw, callback_on_step_end=callback).images[0]
        torch.cuda.synchronize()
        seconds = time.perf_counter()-begin
        peak = torch.cuda.max_memory_allocated()/2**30
        denoise_s = start.elapsed_time(stop)/1000.
    assert trace['index'] == trace['dit'] == len(trace['states']) == n
    assert trace['control'] == sum(w != 0 for w in weights)
    assert trace['batch'] == [2]*n
    assert pipe.scheduler.sigmas.tolist() == ss
    stats = path_stats([trace['z_noise']]+trace['states'])
    array = np.asarray(image)
    if array.std() < 1.0:
        raise ValueError('Blank output. Check VAE and numerical precision.')
    metrics = compare(np.asarray(control)[:,:,0],edges(array),cfg['radius'])
    return image, dict(**metrics, **stats, seconds=seconds, denoise_s=denoise_s, peak_gib=peak,
                       n_dit=n,n_control=trace['control'], cfg_batch=trace['batch'][0],
                       sigmas=ss,weights=weights, noise_hash=sha(trace['z_noise']),
                       condition_hash=sha(trace['z_control']), image_hash=hashlib.sha256(array.tobytes()).hexdigest())


def preprocess(case,cfg):
    file = Path(case['image'])
    assert hashlib.sha256(file.read_bytes()).hexdigest() == case['sha256']
    res = cfg['resolution']
    with Image.open(file) as im:
        im = ImageOps.fit(im.convert('RGB'),(res,res),Image.Resampling.LANCZOS)
        edge = edges(np.asarray(im))
    return Image.fromarray(edge).convert('RGB')


def experiment_id(cfg):
    h = hashlib.sha256(json.dumps(cfg,sort_keys=True).encode())
    for file in ['data/cases.json','scripts/generate.py','scripts/edges.py','scripts/grids.py',
                 'configs/base.lock.json','configs/control.lock.json']:
        h.update(Path(file).read_bytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/pilot.json')
    parser.add_argument('--run',default='runs/pilot',type=Path)
    parser.add_argument('--rank',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--split',choices=['dev','test','all'],default='all')
    parser.add_argument('--arms',nargs='+')
    parser.add_argument('--cases',nargs='+')
    parser.add_argument('--seeds',type=int,nargs='+')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg = json.loads(Path(args.config).read_text())
    cases = json.loads(Path('data/cases.json').read_text())
    identity = experiment_id(cfg)
    arms = args.arms or list(cfg['arms'])
    assert set(arms) <= set(cfg['arms'])
    assert 0 <= args.rank < args.workers
    jobs = []
    for i,case in enumerate(cases):
        if args.split != 'all' and args.split != case['split']:
            continue
        if args.cases and case['id'] not in args.cases:
            continue
        for j,seed in enumerate(args.seeds or cfg['seeds']):
            if (i+j) % args.workers != args.rank:
                continue
            d = args.run / case['id'] / str(seed)
            order = list(arms)
            random.Random(i*10000 + seed).shuffle(order)
            for arm in order:
                src = d/(arm+'.json')
                if src.exists() and src.with_suffix('.png').exists():
                    if json.loads(src.read_text())['experiment'] != identity:
                        raise ValueError(f'Configuration changed. Use a fresh --run directory: {d}')
                else:
                    jobs.append((case,seed,arm,d))
    if not jobs:
        print('No pending jobs on this worker')
        return
    pipe = load_pipe()
    # Warm up and verify the instrumented version is pixel-identical to stock on a dev case.
    c = cases[0]
    control = preprocess(c,cfg)
    warm = (pipe,cfg,c,771,cfg['arms']['base4'],control)
    ref = run_one(*warm,stock=True)
    out, _ = run_one(*warm)
    np.testing.assert_array_equal(np.asarray(ref),np.asarray(out))
    print('Stock / measured 4-step pixel parity OK',flush=True)
    for case,seed,arm,d in jobs:
        d.mkdir(parents=True,exist_ok=True)
        control = preprocess(case,cfg)
        if not (d/'control.png').exists():
            control.save(d/'control.png')
        image,stats = run_one(pipe,cfg,case,seed,cfg['arms'][arm],control)
        image.save(d/(arm+'.png'),compress_level=2)
        stats.update(id=case['id'],seed=seed,arm=arm,split=case['split'],experiment=identity,
                     gpu=os.getenv('CUDA_VISIBLE_DEVICES','0'),device=torch.cuda.get_device_name())
        tmp = d/(arm+'.json.tmp')
        tmp.write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
        tmp.replace(d/(arm+'.json'))
        print(f"{case['id']} {seed} {arm} F1 {stats['f1']:.4f} time {stats['seconds']:.3f} s "
              f"peak {stats['peak_gib']:.2f} GiB",flush=True)


if __name__ == '__main__':
    main()
