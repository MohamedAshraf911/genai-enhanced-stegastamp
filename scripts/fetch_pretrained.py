"""Download and verify the public ytfrdfiw StegaStamp archive parts.

This community copy is not an official release. Git blob hashes verify the
download against the repository listing, not the model's training provenance.
"""

import argparse
import hashlib
import json
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.cache' / 'pretrained' / 'ytfrdfiw'
API = 'https://api.github.com/repos/ytfrdfiw/StegaStamp/contents/saved_models?ref=master'


def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry['size']:
        return False
    digest = hashlib.sha1(f"blob {entry['size']}\0".encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest() == entry['sha']


def download(entry):
    path = CACHE / entry['name']
    if verify(path, entry):
        return path
    for attempt in range(3):
        offset = path.stat().st_size if path.exists() else 0
        if offset >= entry['size']:
            offset = 0
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        try:
            with requests.get(entry['download_url'] + '?download=1', headers=headers, stream=True,
                              timeout=(30, 60)) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise ValueError('Unexpected download range.')
                    mode = 'ab' if offset else 'wb'
                else:
                    mode = 'wb'  # Server ignored Range: restart, never append a full file.
                with path.open(mode) as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            if not verify(path, entry):
                raise ValueError(f'Archive part failed size/Git hash validation: {path.name}')
            return path
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract-only', action='store_true',
                        help='Verify cached parts and extract without network access')
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.extract_only:
        entries = json.loads((CACHE / 'source.json').read_text(encoding='utf-8'))
    else:
        response = requests.get(API, timeout=30)
        response.raise_for_status()
        entries = [entry for entry in response.json()
                   if entry['name'].startswith('stegastamp_pretrained.zip.')]
    entries.sort(key=lambda entry: entry['name'])
    if [entry['name'][-3:] for entry in entries] != ['001', '002', '003']:
        raise ValueError('Expected exactly the three published archive parts.')
    (CACHE / 'source.json').write_text(json.dumps(entries, indent=2) + '\n', encoding='utf-8')
    total = sum(entry['size'] for entry in entries)
    if args.extract_only and not all(verify(CACHE / entry['name'], entry) for entry in entries):
        raise ValueError('Cached archive parts are incomplete or do not match their Git hashes.')
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(download, entry) for entry in entries}
        while pending:
            done, pending = wait(pending, timeout=15)
            for future in done:
                print('Verified:', future.result().name, flush=True)
            downloaded = sum(min((CACHE / entry['name']).stat().st_size, entry['size'])
                             if (CACHE / entry['name']).exists() else 0 for entry in entries)
            print(f'Downloaded {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB', flush=True)
    archive = CACHE / 'stegastamp_pretrained.zip'
    with archive.open('wb') as destination:
        for entry in entries:
            with (CACHE / entry['name']).open('rb') as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b''):
                    destination.write(chunk)
    with zipfile.ZipFile(archive) as zipped:
        print('Archive contents:', flush=True)
        for entry in zipped.infolist():
            print(f'  {entry.filename}: {entry.file_size} bytes', flush=True)
        if args.extract_only:
            expected = {
                'stegastamp_pretrained/saved_model.pb',
                'stegastamp_pretrained/variables/variables.index',
                'stegastamp_pretrained/variables/variables.data-00000-of-00001',
            }
            actual = [entry.filename for entry in zipped.infolist() if not entry.is_dir()]
            if len(actual) != 3 or set(actual) != expected:
                raise ValueError('Archive does not contain exactly the three expected model files.')
            destination = ROOT / 'saved_models' / 'community_ytfrdfiw'
            destination.mkdir(parents=True, exist_ok=False)
            for name in sorted(expected):
                relative = Path(name).relative_to('stegastamp_pretrained')
                target = (destination / relative).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError('Unsafe archive path.')
                target.parent.mkdir(parents=True, exist_ok=True)
                # Reading to EOF verifies each ZIP entry's CRC as well.
                with zipped.open(name) as source, target.open('xb') as output:
                    shutil.copyfileobj(source, output)
            provenance = {
                'source': 'https://github.com/ytfrdfiw/StegaStamp/tree/master/saved_models',
                'status': 'Community mirror; training provenance not independently established.',
                'parts': [{'name': entry['name'], 'size': entry['size'], 'git_blob_sha1': entry['sha']}
                          for entry in entries],
                'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
            }
            (destination / 'source_provenance.json').write_text(
                json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
            print('Extracted:', destination, flush=True)
    print('Archive:', archive, flush=True)


if __name__ == '__main__':
    main()
