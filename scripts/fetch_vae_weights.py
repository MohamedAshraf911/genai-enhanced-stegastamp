"""Cache official CompressAI model-zoo weights and verify filename hash prefixes."""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {1: 'bmshj2018-factorized-prior-1-446d5c7f.pth.tar',
         3: 'bmshj2018-factorized-prior-3-5c6f152b.pth.tar',
         5: 'bmshj2018-factorized-prior-5-866ba797.pth.tar'}


def main():
    directory = ROOT / '.cache/torch/hub/checkpoints'
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for quality, name in FILES.items():
        path = directory / name
        url = 'https://compressai.s3.amazonaws.com/models/v1/' + name
        if not path.exists():
            temporary = directory / (name + '.partial')
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as stream:
                while chunk := response.read(1024*1024):
                    stream.write(chunk)
            digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
            if not digest.startswith(name.split('-')[-1].split('.')[0]):
                raise ValueError('Weight hash does not match official model-zoo filename: ' + name)
            temporary.replace(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not digest.startswith(name.split('-')[-1].split('.')[0]):
            raise ValueError('Cached weight checksum mismatch: ' + name)
        records.append({'quality': quality, 'file': name, 'url': url, 'sha256': digest, 'bytes': path.stat().st_size})
        print('Verified', name, flush=True)
    (ROOT / '.cache/torch/weights_provenance.json').write_text(json.dumps(records, indent=2)+'\n')


if __name__ == '__main__':
    main()
