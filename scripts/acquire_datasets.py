"""Download public research archives with resumable transfers and recorded provenance."""
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'datasets'
PART_MD5 = ['3e6004b6e165dac20597d26b7f8f7602','36375feaa57480718aa9ee5ca5b56282',
            '9ce41f1a4bfb2fc43cc9e527c10d4b8d','f8eee28525001f7b48819985ff960ecf',
            'aafaf9a4a7e40e6d50100ebb59095ea8','4963fcc70074f5a40f8c10eea64c3e00',
            '8f6c405c5d90f1aeba090e55317f16df','1ed0b8093c45b36497284cfb5fdb5a58',
            '01408eb3f6782b54aa00f401a3b533fc','0437efd6c0028a04032dcb92d10e3734',
            '9fc24b9a02ab4181636b3a99366966e3','3c9b99f2acc42c98ba8a34e90e0c3436',
            'f8b1145e3d261057243c9da49a88c5b0']


def digest(path, algorithm='sha256'):
    value=hashlib.new(algorithm)
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            value.update(block)
    return value.hexdigest()


def download(url, destination, md5=None):
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists() and (md5 is None or digest(destination,'md5')==md5):
        return {'file':destination.name,'sha256':digest(destination),'source':url}
    partial=destination.with_suffix(destination.suffix+'.partial')
    subprocess.run(['curl.exe','--location','--fail','--retry','8','--retry-all-errors','--retry-delay','2','--connect-timeout','30',
                    '--continue-at','-','--output',str(partial),url],check=True)
    if md5 and digest(partial,'md5')!=md5:
        raise ValueError(f'Checksum mismatch: {destination.name}')
    partial.replace(destination)
    print(f'Completed {destination.name}',flush=True)
    return {'file':destination.name,'sha256':digest(destination),'source':url}


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    tasks=[('https://www.kaggle.com/api/v1/datasets/download/yassershrief/hockey-fight-vidoes',
            ROOT/'hockey.zip',None)]
    for index,md5 in enumerate(PART_MD5,1):
        name=f'RWF-2000.7z.{index:03d}'
        tasks.append((f'https://zenodo.org/records/15687512/files/{name}?download=1',ROOT/name,md5))
    provenance=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        future_map={pool.submit(download,*task):task for task in tasks}
        for future in concurrent.futures.as_completed(future_map):
            try:
                provenance.append(future.result())
            except Exception as error:
                print(f'FAILED {future_map[future][1].name}: {error}',flush=True)
            (ROOT/'provenance.json').write_text(json.dumps(provenance,indent=2))
    if len(provenance)!=len(tasks):
        raise SystemExit('Some archives failed; inspect logs and rerun to resume')


if __name__=='__main__':
    main()
