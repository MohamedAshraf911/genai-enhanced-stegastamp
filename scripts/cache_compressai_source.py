"""Fetch the verified PyPI source distribution for a local Windows wheel build."""
import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    directory = ROOT / '.cache/compressai-source'
    if (directory / 'source.json').exists():
        print('Source already cached.')
        return
    with urllib.request.urlopen('https://pypi.org/pypi/compressai/1.2.8/json', timeout=90) as response:
        info = json.load(response)
    entry = next(e for e in info['urls'] if e['packagetype'] == 'sdist')
    with urllib.request.urlopen(entry['url'], timeout=90) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry['digests']['sha256']:
        raise ValueError('Source distribution checksum mismatch.')
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        archive.extractall(directory, filter='data')
    (directory / 'source.json').write_text(json.dumps({'url': entry['url'], 'sha256': digest,
        'version': '1.2.8', 'source_modified': False}, indent=2)+'\n')
    print(directory / 'compressai-1.2.8')


if __name__ == '__main__':
    main()
