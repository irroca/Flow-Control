"""Prepare a separate replay workspace from a checkout. Standard library + curl."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.parse import quote

if __package__:
    from .fetch import SETS, URL
else:
    from fetch import SETS, URL

ROOT = Path(__file__).resolve().parents[1]
MARKER = '.flow-control-inputs'
SOURCE = ('configs', 'data', 'docs', 'phase2', 'phase3', 'phase4', 'scripts', 'tests',
          'archive_tools', 'requirements.lock', 'requirements.txt')
PRE = ('results/phase3/train', 'results/phase3/grid/trace')
REF = (*PRE, 'results/phase3/grid/rows.csv', 'results/phase3/bench/grid/environment.json',
       'results/phase2/stock.json', 'results/phase2/timing.csv', 'results/phase2/timing_summary.csv',
       'results/phase4/audit-remote.json', 'results/phase4/decision.json',
       'results/phase4/models.json', 'results/phase4/rows.csv')
COCO = ('https://s3.amazonaws.com/images.cocodataset.org/',
        'https://s3.us-east-1.amazonaws.com/images.cocodataset.org/')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def assets(group):
    if group in ('all', 'data'):
        for folder in ('data', 'data/phase2', 'data/phase3', 'data/phase3_grid', 'data/phase4'):
            for r in json.loads((ROOT / folder / 'cases.json').read_bytes()):
                rel = Path(r['image'])
                if rel.parent != Path(folder) / 'originals':
                    raise ValueError(rel)
                if folder == 'data':
                    source = r['source']
                    owner, repo, ref, path = source.split('/', 6)[3:]
                    urls = [source, f'https://api.github.com/repos/{owner}/{repo}/contents/{path}?ref={ref}']
                else:
                    urls = [b+'val2017/'+rel.name for b in COCO]
                yield rel, r['sha256'], urls, None, None
        yield (Path('data/phase2/captions.deflate'),
               '7f74a81ef4359c4594180b8be025a3bb11e7ff6c8409d60c6c9d33d074b378c0',
               [b+'annotations/annotations_trainval2017.zip' for b in COCO],
               805705, '178103285-178908989')
    if group in ('all', 'models'):
        pinned = json.loads((ROOT/'results/phase4/models.json').read_bytes())
        for name in ('base', 'control', 'siglip'):
            for entry in json.loads((ROOT/'configs'/f'{name}.lock.json').read_bytes()):
                rel = Path('models') / name / entry['path']
                if rel.is_absolute() or '..' in rel.parts or pinned[rel.as_posix()] != entry['sha256']:
                    raise ValueError(rel)
                path = quote(entry['path'])
                urls = [f'{URL}/models/{SETS[name]}/resolve/{rev}/{path}'
                        for rev in (entry['revision'], 'master')]
                yield rel, entry['sha256'], urls, entry['size'], None


def restore(job, dest, local, offline):
    rel, expected, urls, size, span = job
    out = dest/rel
    part = out.with_name(out.name+'.part')
    if dest not in out.resolve().parents or out.is_symlink() or part.is_symlink():
        raise ValueError(f'Unsafe output: {out}')
    def valid(p):
        return p.is_file() and (size is None or p.stat().st_size == size) and digest(p) == expected
    if out.exists():
        if not valid(out):
            raise ValueError(f'Existing file differs, move it aside: {out}')
        return 'verified'
    out.parent.mkdir(parents=True, exist_ok=True)
    if local and (local/rel).is_file():
        shutil.copyfile(local/rel, part)
        if not valid(part):
            raise ValueError(f'Bad local source: {local/rel}')
        part.replace(out)
        return 'copied'
    if offline:
        raise FileNotFoundError(f'Missing offline input: {rel}')
    for url in urls:
        cmd = ['curl','--fail','--silent','--show-error','--location','--proto','=https',
               '--retry','3','--connect-timeout','20','--speed-limit','1024','--speed-time','90']
        if rel.parts[0] == 'data':
            cmd.extend(['--retry','2','--retry-all-errors','--connect-timeout','10',
                        '--max-time','100' if span else '35'])
        if url.startswith('https://raw.githubusercontent.com/'):
            cmd.extend(['--retry','0','--connect-timeout','6','--max-time','15'])
        if url.startswith('https://api.github.com/'):
            cmd.extend(['-H','Accept: application/vnd.github.raw+json'])
        if span:
            cmd.extend(['--range',span,'--max-filesize',str(size)])
        if size and not span and part.exists() and 0 < part.stat().st_size < size:
            rc = subprocess.run(cmd+['-C','-','-o',str(part),url]).returncode
            if not rc and valid(part):
                part.replace(out)
                return 'downloaded'
        if not subprocess.run(cmd+['-o',str(part),url]).returncode and valid(part):
            part.replace(out)
            return 'downloaded'
    raise RuntimeError(f'Unable to obtain matching bytes: {rel} (SHA-256 {expected})')


def sources():
    # Never copy a local environment, raw input folder or previous run.
    for prefix in SOURCE:
        path = ROOT/prefix
        if path.is_file():
            yield Path(prefix), path
        else:
            for p in sorted(path.rglob('*')):
                if p.is_file() and p.suffix in {'.json','.md','.py','.sh','.html','.cu','.txt','.cjs'}:
                    if not {'__pycache__','originals'}.intersection(p.parts) and not p.name.startswith('.'):
                        yield p.relative_to(ROOT), p
    for prefix in REF:
        path = ROOT/prefix
        for p in sorted(path.rglob('*')) if path.is_dir() else [path]:
            if p.is_file() and p.suffix in {'.csv','.safetensors','.json'}:
                rel = p.relative_to(ROOT)
                if prefix in PRE:
                    yield rel, p
                yield Path('original')/rel, p


def main():
    from collections import Counter
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--group',choices=('all','data','models'),default='all')
    parser.add_argument('--local',type=Path,help='Read matching data/ and models/ from a local directory first')
    parser.add_argument('--offline',action='store_true',help='Never download missing assets')
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    dest=args.destination.expanduser().resolve()
    if dest==ROOT or ROOT in dest.parents or not 1<=args.workers<=32:
        parser.error('Choose a separate workspace outside the checkout and 1–32 workers')
    jobs=list(assets(args.group))
    if len({j[0] for j in jobs})!={'all':693,'data':653,'models':40}[args.group]:
        raise ValueError('Unexpected asset inventory')
    files=dict(sources())
    print(f'{len(files)} source/reference files, {len(jobs)} external inputs → {dest}',flush=True)
    if args.plan:
        return
    if not dest.exists():
        dest.mkdir(mode=0o700,parents=True)
        (dest/MARKER).touch(exist_ok=False)
    if not (dest/MARKER).is_file() or (dest/'.replay_workspace').exists():
        parser.error('Use a new directory or resume an unfinished preparation')
    for rel,p in files.items():
        target=dest/rel
        if p.is_symlink() or dest not in target.resolve().parents or target.is_symlink():
            raise ValueError(rel)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            shutil.copy2(p,target)
        if digest(target)!=digest(p):
            raise ValueError(f'Source mismatch, choose a new workspace: {rel}')
    counts=Counter()
    failed = []
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures=[pool.submit(restore,j,dest,args.local,args.offline) for j in jobs]
        try:
            for i,f in enumerate(concurrent.futures.as_completed(futures),1):
                try:
                    counts[f.result()]+=1
                except RuntimeError as exc:
                    failed.append(str(exc))
                    print(exc, flush=True)
                if i%50==0 or i==len(jobs):
                    print(i,dict(counts),flush=True)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    if failed:
        raise SystemExit(f'{len(failed)} downloads failed. Re-run the same command to retry missing files.')
    if args.group=='all':
        for folder in ('logs/rebuild','export','cache','runs','results/phase4'):
            (dest/folder).mkdir(parents=True,exist_ok=True)
        (dest/'.replay_workspace').touch(exist_ok=False)
        print('Ready for environment setup and replay.')
    else:
        print('Partial workspace. Run again with --group all to enable the full replay.')


if __name__=='__main__':
    main()
