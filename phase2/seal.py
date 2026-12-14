"""Reopen every PNG, validate score provenance, and bind the snapshot to the exact table."""
import hashlib
import json
from pathlib import Path
from PIL import Image
from phase2.design import fingerprint,load,seed_for
from scripts.summarize import save

OUT=Path('results/phase2')
def sha(data):
    return hashlib.sha256(data).hexdigest()

def provenance(cfg,cases):
    return dict(experiment=fingerprint(cfg),manifest=cfg['manifest_sha256'],
                scoring=sha(Path('phase2/score.py').read_bytes()+Path('configs/siglip.lock.json').read_bytes()),
                samples=len(cases),rows=len(cases)*len(cfg['arms']))

def main():
    cfg,cases=load()
    meta=provenance(cfg,cases)
    info=json.loads((OUT/'verification.json').read_bytes())
    if any(info[k]!=v for k,v in meta.items()):
        raise ValueError('Mismatched generation or scoring provenance')
    data=(OUT/'traces.json').read_bytes()
    rows=json.loads(data)
    if len(rows)!=meta['rows']:
        raise ValueError('Incomplete traces')
    cache=Path('cache/phase2_scores')/meta['experiment']/meta['scoring']
    idx=0
    files=[]
    for i,c in enumerate(cases):
        folder=Path('runs/phase2')/c['id']/str(seed_for(cfg,i))
        cached=json.loads((cache/(c['id']+'.json')).read_bytes())
        blocks=[]
        for arm in cfg['arms']:
            payload=(folder/(arm+'.json')).read_bytes()
            blocks.append(payload)
            r=rows[idx]
            if r['arm']!=arm or r['id']!=c['id'] or any(r[k]!=v for k,v in json.loads(payload).items()):
                raise ValueError(f'Different source row at {idx}')
            with Image.open(folder/(arm+'.png')) as im:
                if sha(im.convert('RGB').tobytes())!=r['image_hash']:
                    raise ValueError(f'Changed PNG at {idx}')
            idx+=1
        if cached['source']!=sha(b''.join(blocks)) or cached['rows']!=rows[idx-len(blocks):idx]:
            raise ValueError(f'Changed score cache at {idx}')
        files.append(dict(id=c['id'],json_sha256=cached['source'],scores_sha256=sha(json.dumps(cached['rows']).encode())))
    save(OUT/'blocks.csv',files)
    meta.update(traces_sha256=sha(data),blocks_sha256=sha((OUT/'blocks.csv').read_bytes()))
    (OUT/'snapshot.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Verified raw outputs and metrics',meta)

def read_snapshot(cfg,cases):
    meta=json.loads((OUT/'snapshot.json').read_bytes())
    data=(OUT/'traces.json').read_bytes()
    expected=provenance(cfg,cases)
    expected.update(traces_sha256=sha(data),blocks_sha256=sha((OUT/'blocks.csv').read_bytes()))
    if meta!=expected: raise ValueError('Mismatched result snapshot')
    return json.loads(data)
if __name__=='__main__':
    main()
