"""Download public ModelScope files within the project. Verify every file against SHA-256."""
import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import subprocess
import time

URL = 'https://modelscope.cn'
SETS = {
    'base': 'stabilityai/stable-diffusion-3.5-medium',
    'control': 'tensorart/SD3.5M-Controlnet-Canny',
    'turbo': 'tensorart/stable-diffusion-3.5-medium-turbo',
    'siglip': 'google/siglip-base-patch16-224',
}

def wanted(name, path):
    if path in {'README.md', 'LICENSE.md'}:
        return True
    if name == 'base':
        return (path == 'model_index.json' or path.partition('/')[0] in
                {'scheduler','text_encoder','text_encoder_2','text_encoder_3','tokenizer',
                 'tokenizer_2','tokenizer_3','transformer','vae'}) and '.fp16' not in path
    if name == 'control':
        return path in {'config.json', 'diffusion_pytorch_model.safetensors', 'asset/canny.png'}
    if name == 'turbo':
        return path.startswith('transformer/')
    return path in {'config.json','preprocessor_config.json','pytorch_model.bin','model.safetensors',
                    'spiece.model','merges.txt','vocab.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json'}

def curl(url, *extra):
    return subprocess.check_output(['curl','-fsSL','--retry','4','--retry-all-errors','--connect-timeout','12',
                                    '--speed-limit','1024','--speed-time','60', *extra, url])

def manifest(name):
    repo = SETS[name]
    pin = Path('configs') / (name + '.lock.json')
    if pin.exists():
        return json.loads(pin.read_text())
    resp = json.loads(curl(f'{URL}/api/v1/models/{repo}/repo/files?Recursive=true'))
    items = [{'path':f['Path'], 'size':f['Size'], 'sha256':f['Sha256'], 'revision': f['Revision']}
             for f in resp['Data']['Files'] if f['Type'] != 'tree' and wanted(name,f['Path'])]
    assert items and all(len(f['sha256']) == 64 for f in items)
    if any(f['path']=='model.safetensors' for f in items):
        items = [f for f in items if f['path'] != 'pytorch_model.bin']
    pin.parent.mkdir(exist_ok=True)
    pin.write_text(json.dumps(items,indent=2)+'\n')
    return items

def digest(p):
    with p.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()

def download_part(url, loc, start, end):
    if loc.exists() and loc.stat().st_size == end-start:
        return
    for attempt in range(4):
        try:
            curl(url,'-r',f'{start}-{end-1}', '-o',str(loc))
            if loc.stat().st_size == end-start:
                return
        except subprocess.CalledProcessError:
            pass
        time.sleep(2 ** attempt)
    raise ValueError(f'Bad byte range: {loc}')

def segmented(url, tmp, total, workers):
    import shutil
    start = tmp.stat().st_size if tmp.exists() else 0
    spans = [(a, min(total, a+2**24)) for a in range(start, total, 2**24)]
    with cf.ThreadPoolExecutor(workers) as pool:
        jobs = {a:pool.submit(download_part,url,Path(f'{tmp}.{a}'),a,b) for a,b in spans}
        with tmp.open('ab') as fp:
            for a,b in spans:
                jobs[a].result()
                loc = Path(f'{tmp}.{a}')
                with loc.open('rb') as part:
                    shutil.copyfileobj(part,fp,1024*1024)
                fp.flush()
                loc.unlink()
    assert tmp.stat().st_size == total

def get(name, obj):
    path = obj['path']
    assert '..' not in Path(path).parts and not Path(path).is_absolute()
    out = Path('models') / name / path
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.is_file() and digest(out) == obj['sha256']:
        return
    tmp = out.with_suffix(out.suffix+'.part')
    for attempt in range(3):
        if tmp.exists() and tmp.stat().st_size >= obj['size']:
            tmp.unlink()
        start = time.time()
        try:
            url = f"{URL}/models/{SETS[name]}/resolve/master/{path}"
            if args.parts > 1 and obj['size'] > 2**25:
                segmented(url,tmp,obj['size'],args.parts)
            else:
                curl(url, '-C','-', '-o', str(tmp))
            if digest(tmp) == obj['sha256']:
                tmp.replace(out)
                print('verified', name, path, obj['size'], round(time.time()-start,1), flush=True)
                return
        except subprocess.CalledProcessError as e:
            print(e, flush=True)
        time.sleep(2)
    raise RuntimeError(f'Failed to verify {out}')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='+', choices=list(SETS))
    ap.add_argument('--workers', default=8,type=int)
    ap.add_argument('--parts', default=1,type=int)
    args = ap.parse_args()
    jobs = sorted(((name,f) for name in args.names for f in manifest(name)), key=lambda p:-p[1]['size'])
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for job in cf.as_completed([pool.submit(get,*j) for j in jobs]):
            job.result()
