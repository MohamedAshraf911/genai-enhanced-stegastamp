"""Cache the upstream attacker source with a resolved commit and SHA-256 records."""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'StegaStamp-course-experiment'})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def main():
    target = ROOT / '.cache/watermarkattacker'
    target.mkdir(parents=True, exist_ok=True)
    repo = 'XuandongZhao/WatermarkAttacker'
    source_path = target / 'source.json'
    source = json.loads(source_path.read_text()) if source_path.exists() else None
    commit = source['commit'] if source else '2637dd2c3b84a3037dd3940b401090e8bcebe1f6'
    records = source['files'] if source else []
    cached_names = {record['file'] for record in records}
    for name in ['wmattacker.py', 'LICENSE', 'README.md', 'regen_pipe.py']:
        if name in cached_names:
            path = target / name
            record = next(record for record in records if record['file'] == name)
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']:
                continue
            raise ValueError(f'Existing cached source checksum mismatch: {path}')
        url = f'https://raw.githubusercontent.com/{repo}/{commit}/{name}'
        data = get(url)
        (target / name).write_bytes(data)
        records.append({'file': name, 'url': url, 'sha256': hashlib.sha256(data).hexdigest()})
    source_path.write_text(json.dumps({'repository': repo, 'commit': commit, 'files': records}, indent=2)+'\n')
    print('Cached upstream source at', commit)


if __name__ == '__main__':
    main()
