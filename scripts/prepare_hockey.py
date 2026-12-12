"""Extract public Hockey archive safely and create a reproducible manifest."""
import csv
import hashlib
import json
import zipfile
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    archive=ROOT/'data/datasets/hockey.zip'
    target=ROOT/'data/datasets/hockey'
    if not archive.is_file():
        raise FileNotFoundError('Hockey archive download must complete first')
    target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for info in source.infolist():
            path=(target/info.filename).resolve()
            if not path.is_relative_to(target.resolve()) or info.file_size>1024**3:
                raise ValueError('Unsafe archive member')
            if (info.external_attr>>16)&0o170000==0o120000:
                raise ValueError('Archive symlink rejected')
        source.extractall(target)
    rows=[]
    for path in sorted(target.rglob('*')):
        if path.suffix.lower() not in {'.avi','.mp4','.mov'}:
            continue
        relative=path.relative_to(target).as_posix()
        name=path.name.lower()
        parts={part.lower() for part in path.parts}
        if re.match(r'^no\d+.*\.avi$',name) or name.startswith(('nofi','nonfi')) or parts & {'non-fight','nonfight','nonviolence','non-violence'}:
            label=0
        elif name.startswith('fi') or parts & {'fight','fights','violence'}:
            label=1
        else:
            raise ValueError(f'Ambiguous label: {relative}; inspect source labels')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        # Duplicate content shares a group. Match/source IDs are unavailable and must not be invented.
        rows.append(dict(video_id='hockey-'+digest[:20],relative_path=relative,label=str(label),
                         dataset_source='hockey',split='unassigned',source_group_id=digest))
    if not rows:
        raise ValueError('No Hockey videos found')
    import sys
    sys.path.insert(0,str(ROOT/'ml'))
    from vista_ml.data import partition
    unique={r['video_id']:r for r in rows}
    rows=partition(list(unique.values()),seed=42)
    manifest=ROOT/'data/hockey-manifest.csv'
    with manifest.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print(json.dumps({'videos':len(rows),'manifest':str(manifest),
                      'limitation':'Source match IDs unavailable; duplicate hashes prevent exact-copy leakage only'}))


if __name__=='__main__':
    main()
