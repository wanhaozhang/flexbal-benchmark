"""Import pre-packed EP32 Top8 IDs only. No padding, remapping or token resampling."""
import argparse
import csv
import io
import hashlib
import tempfile
from pathlib import Path
import numpy as np
import generate
import routes


def build(index, dest):
    if dest.exists():
        raise FileExistsError(dest)
    with index.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('No trace rows')
    seen = set()
    mapping = []
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / 'data'
        add, finish = generate.writer(root)
        for i, row in enumerate(rows):
            alias = f'trace{i:05d}'
            key = tuple(int(row[k]) for k in ('step', 'microbatch', 'layer'))
            if min(key) < 0 or key in seen:
                raise ValueError(f'Invalid or duplicate trace key {key}')
            seen.add(key)
            path = (index.parent / row['file']).resolve()
            if not path.is_relative_to(index.parent.resolve()) or path.suffix != '.npy':
                raise ValueError('Trace must be an NPY file under the index directory')
            buf = path.read_bytes()
            if hashlib.sha256(buf).hexdigest() != row['sha256']:
                raise ValueError(f'Trace checksum mismatch {key}')
            ids = np.load(io.BytesIO(buf), allow_pickle=False)
            routes.count_routes(ids, 4096)
            # Chronology stays in mapping.csv. Do not use recorder IDs as source ranks.
            add(alias, alias, 'external_ids', 'supplied', [(-1, key[0], key[2])],
                [np.ascontiguousarray(ids)], [-1])
            mapping.append(dict(alias=alias, step=key[0], microbatch=key[1], layer=key[2],
                                input_sha256=row['sha256']))
        finish()
        generate.write(root / 'mapping.csv', mapping)
        with (root / 'inputs.sha256').open('a', encoding='ascii') as f:
            f.write(f"{routes.sha(root / 'mapping.csv')}  mapping.csv\n")
        root.rename(dest)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('index', type=Path)
    ap.add_argument('--out', type=Path, default=generate.P / 'traces')
    args = ap.parse_args()
    build(args.index, args.out)
