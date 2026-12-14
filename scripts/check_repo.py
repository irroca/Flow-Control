"""Check the Git reference subset offline, without ML dependencies or public assets."""
import hashlib
import json
from pathlib import Path

from archive_tools.compare_results import compare, original_hashes
from phase4.audit import audit


def main():
    root = Path('results')
    expected = original_hashes(root)
    count = 0
    for name, h in expected.items():
        path = root / name
        if path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() != h:
                raise ValueError(f'Changed reference file: {path}')
            count += 1
    for name in ['linear', 'point', 'conv', 'cache']:
        path = root / 'phase3/train' / (name + '.safetensors')
        metadata = json.loads(path.with_suffix('.json').read_bytes())
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata['weights_sha256']:
            raise ValueError(f'Changed trained head: {name}')
    for lock in ('phase4', 'phase3_grid'):
        for name, h in json.loads(Path('configs', lock + '.lock.json').read_bytes()).items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != h:
                raise ValueError(f'Experiment lock mismatch: {name}')
    if audit() != json.loads((root/'phase4/audit-local.json').read_bytes()):
        raise ValueError('Phase 4 trace, score or gallery audit changed')
    result = compare(root, root)
    coverage = result['coverage']
    if (result['status'] != 'equal_stable_fields' or coverage['csv_compared'] != 116
            or coverage['json_compared'] != 16 or coverage['matched_rgb_at_same_key'] != 6860):
        raise ValueError(result['errors'] or coverage)
    print(f'Checked {count} historical file hashes, four heads and 400 comparison sheets.')
    print('Read 116 CSVs, 16 key JSON files and 6,860 stored output hashes. No inference performed.')


if __name__ == '__main__':
    main()
