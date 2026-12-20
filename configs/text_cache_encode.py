"""Cache exact SD3 text features once per prompt. No control or generation model needed."""
import hashlib
from pathlib import Path
import torch
from diffusers import StableDiffusion3Pipeline
from safetensors.torch import load_file,save_file
from phase2.design import load

def key(prompt):
    h = hashlib.sha256(Path('configs/base.lock.json').read_bytes()+Path(__file__).read_bytes())
    h.update(prompt.encode())
    return Path('cache/phase2_text')/(h.hexdigest()+'.safetensors')

def read(prompt,device='cuda'):
    f = load_file(str(key(prompt)),device='cpu')
    if f['tokens'].shape!=(1,333,4096) or f['pooled'].shape!=(1,2048):
        raise ValueError('Unexpected text embedding dimensions')
    return f['tokens'].to(device),f['pooled'].to(device)

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cfg,cases=load()
    prompts=[cfg['negative']]+[c['prompt'] for c in cases]
    todo=[p for p in prompts if not key(p).exists()]
    if todo:
        pipe = StableDiffusion3Pipeline.from_pretrained('models/base', transformer=None, vae=None,
              local_files_only=True,use_safetensors=True,torch_dtype=torch.float16).to('cuda')
        assert pipe.text_encoder_3 is not None
        for i,prompt in enumerate(todo):
            a,_,b,_=pipe.encode_prompt(prompt=prompt,prompt_2=None,prompt_3=None,device=torch.device('cuda'),do_classifier_free_guidance=False)
            if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                raise FloatingPointError('Nonfinite text features')
            f=key(prompt)
            f.parent.mkdir(parents=True,exist_ok=True)
            t=f.with_suffix('.tmp')
            save_file({'tokens':a.cpu().contiguous(),'pooled':b.cpu().contiguous()},str(t))
            t.replace(f)
            if i%32==0: print(i+1,len(todo),a.shape,b.shape,flush=True)
    for p in prompts:
        read(p,'cpu')
    print('Verified',len(prompts),'prompt embeddings')

if __name__=='__main__':
    main()
