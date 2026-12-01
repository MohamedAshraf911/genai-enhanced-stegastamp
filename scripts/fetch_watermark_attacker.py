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
    if (target / 'source.json').exists():
        print('Source already cached; not overwriting.')
        return
    target.mkdir(parents=True, exist_ok=True)
    repo = 'XuandongZhao/WatermarkAttacker'
    commit = json.loads(get(f'https://api.github.com/repos/{repo}/commits/main'))['sha']
    records = []
    for name in ['wmattacker.py', 'LICENSE', 'README.md']:
        url = f'https://raw.githubusercontent.com/{repo}/{commit}/{name}'
        data = get(url)
        (target / name).write_bytes(data)
        records.append({'file': name, 'url': url, 'sha256': hashlib.sha256(data).hexdigest()})
    (target / 'source.json').write_text(json.dumps({'repository': repo, 'commit': commit, 'files': records}, indent=2)+'\n')
    print('Cached upstream source at', commit)


if __name__ == '__main__':
    main()
