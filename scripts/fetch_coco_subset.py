"""Fetch 500 COCO val2017 covers from the official S3 bucket.

Read only the ZIP file index, then fetch selected JPEGs individually. Verify
their lengths and CRCs against the official archive, and record SHA-256 hashes.
The three published pilot covers are excluded before seed-42 sampling.
"""

import hashlib
import io
import json
import random
import re
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BUCKET = 'https://s3.amazonaws.com/images.cocodataset.org'
ARCHIVE = BUCKET + '/zips/val2017.zip'
OUTPUT = ROOT / 'data' / 'coco' / 'subset_500'
EXCLUDED = {'000000021167.jpg', '000000107554.jpg', '000000260657.jpg'}


def get_range(value, expected_etag=None):
    headers = {'Range': f'bytes={value}'}
    if expected_etag:
        headers['If-Match'] = expected_etag
    with requests.get(ARCHIVE, headers=headers, stream=True, timeout=(20, 60)) as response:
        response.raise_for_status()
        if response.status_code != 206:
            raise ValueError('Server ignored Range; refusing to download the whole archive.')
        content_range = response.headers.get('Content-Range', '')
        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', content_range)
        if not match:
            raise ValueError('Missing or invalid Content-Range.')
        first, last, total = map(int, match.groups())
        data = response.content
        if len(data) != last - first + 1:
            raise ValueError('Range length mismatch.')
        return data, first, total, response.headers.get('ETag')


def official_index():
    tail, _, _, etag = get_range('-65536')
    position = tail.rfind(b'PK\x05\x06')
    if position < 0:
        raise ValueError('ZIP end record not found.')
    end = bytearray(tail[position:])
    _, disk, start_disk, _, entries, size, offset, comment_length = struct.unpack('<4s4H2LH', end[:22])
    if disk or start_disk or len(end) != 22 + comment_length or entries != 5001:
        raise ValueError('Unexpected official val2017 ZIP layout.')
    central, actual_offset, _, _ = get_range(f'{offset}-{offset + size - 1}', etag)
    if actual_offset != offset or len(central) != size:
        raise ValueError('ZIP directory range mismatch.')
    # A directory-only ZIP lets zipfile parse names and CRCs without image data.
    struct.pack_into('<L', end, 16, 0)
    with zipfile.ZipFile(io.BytesIO(central + end)) as index:
        images = [entry for entry in index.infolist()
                  if re.fullmatch(r'val2017/\d{12}\.jpg', entry.filename)]
    if len(images) != 5000:
        raise ValueError('Expected 5,000 COCO val2017 images.')
    return images, etag


def matches(path, entry):
    return (path.is_file() and path.stat().st_size == entry['bytes']
            and zlib.crc32(path.read_bytes()) == entry['crc32'])


def fetch(entry):
    path = OUTPUT / entry['filename']
    if not matches(path, entry):
        for attempt in range(3):
            try:
                response = requests.get(entry['url'], timeout=(20, 60))
                response.raise_for_status()
                data = response.content
                if len(data) != entry['bytes'] or zlib.crc32(data) != entry['crc32']:
                    raise ValueError(f"Image differs from official ZIP: {entry['filename']}")
                with Image.open(io.BytesIO(data)) as image:
                    image.verify()
                path.write_bytes(data)
                break
            except (requests.RequestException, ValueError, OSError):
                if attempt == 2:
                    raise
                time.sleep(2)
    with Image.open(path) as image:
        width, height = image.size
    return {**entry, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'width': width, 'height': height}


def main():
    images, etag = official_index()
    candidates = sorted((entry for entry in images if Path(entry.filename).name not in EXCLUDED),
                        key=lambda entry: entry.filename)
    selected = random.Random(42).sample(candidates, 500)
    entries = [{'filename': Path(entry.filename).name, 'crc32': entry.CRC,
                'bytes': entry.file_size, 'url': BUCKET + '/' + entry.filename}
               for entry in selected]
    plan = {'dataset': 'COCO 2017 validation', 'source_archive': ARCHIVE, 'archive_etag': etag,
            'seed': 42, 'num_images': 500, 'excluded_pilot_filenames': sorted(EXCLUDED),
            'images': entries}
    plan_path = OUTPUT / 'source_plan.json'
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        if not plan_path.is_file() or json.loads(plan_path.read_text()) != plan:
            raise FileExistsError('Existing dataset folder does not match this download plan.')
        allowed = {entry['filename'] for entry in entries} | {'source_plan.json', 'manifest.json'}
        if any(path.name not in allowed for path in OUTPUT.iterdir()):
            raise FileExistsError('Unexpected files in dataset folder; refusing to modify it.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    results = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(fetch, entry) for entry in entries]
        for index, future in enumerate(as_completed(jobs), 1):
            entry = future.result()
            results[entry['filename']] = entry
            if index % 25 == 0:
                print(f'Verified {index}/500 images', flush=True)
    manifest = {**plan, 'images': [results[entry['filename']] for entry in entries]}
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Ready: {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
