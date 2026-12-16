"""Download the official FLUX.2 [klein] 4B model files (Black Forest Labs, Apache 2.0) from Hugging Face.

- Only the files on the list below are fetched (about 16 GB).
- Everything comes from one pinned commit, and every file is checked against the fingerprint the repository
  publishes: SHA-256 for the large files, the git blob SHA-1 for the small text files.
- Partial files resume. The download pauses while Valorant runs, and stops if free disk space would drop below 5 GB.

usage: python -I download_klein.py <target folder>
"""
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = 'black-forest-labs/FLUX.2-klein-4B'
HOST = 'https://huggingface.co'
UA = 'WallpaperBuild/1.0 (generic client)'
MIN_FREE = 5e9
# path -> rough size from the research notes: a sanity check only; the real check is the published fingerprint
FILES = {
    'model_index.json': 446,
    'LICENSE.md': 9580,
    'scheduler/scheduler_config.json': 486,
    'transformer/config.json': 541,
    'transformer/diffusion_pytorch_model.safetensors': 7.75e9,
    'text_encoder/config.json': 1540,
    'text_encoder/generation_config.json': 214,
    'text_encoder/model.safetensors.index.json': 32900,
    'text_encoder/model-00001-of-00002.safetensors': 4.97e9,
    'text_encoder/model-00002-of-00002.safetensors': 3.08e9,
    'vae/config.json': 821,
    'vae/diffusion_pytorch_model.safetensors': 168e6,
}
TOK_DIR = 'tokenizer/'  # every file in it: about 7 files, 15.9 MB
SAFE = re.compile(r'^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?$')
TASKLIST = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'tasklist.exe')


class Paused(Exception):
    pass


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def get_json(url):
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept': 'application/json'})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read(50_000_000)), r.headers
        except (urllib.error.URLError, OSError, ValueError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404):
                raise RuntimeError(f'{url}: HTTP {e.code} (the files may need an account now; not continuing)')
            log(f'  {url}: {e}; trying again')
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f'{url}: no answer after several tries')


def gaming():
    try:
        r = subprocess.run([TASKLIST, '/FI', 'IMAGENAME eq VALORANT-Win64-Shipping.exe', '/NH'],
                           capture_output=True, text=True, timeout=30)
        return 'VALORANT-Win64-Shipping' in r.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def wait_while_gaming():
    if gaming():
        log('Valorant is running: download paused')
        while gaming():
            time.sleep(30)
        log('Valorant closed: download continues')


def file_hash(path, kind, size):
    if kind == 'sha256':
        h = hashlib.sha256()
    else:
        h = hashlib.sha1()
        h.update(b'blob %d\x00' % size)
    with open(path, 'rb') as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def plan(target):
    info, _ = get_json(f'{HOST}/api/models/{REPO}')
    if info.get('id') != REPO:
        raise RuntimeError(f'unexpected model id {info.get("id")!r}')
    if info.get('gated') not in (False, None) or info.get('private') or info.get('disabled'):
        raise RuntimeError(f'the model is gated/private/disabled now (gated={info.get("gated")!r}); not continuing')
    if 'license:apache-2.0' not in (info.get('tags') or []):
        raise RuntimeError('the model page no longer says Apache 2.0; not continuing')
    sha = info.get('sha', '')
    if not re.fullmatch(r'[0-9a-f]{40}', sha):
        raise RuntimeError(f'bad commit id {sha!r}')
    # every file of that commit, with sizes and fingerprints (the listing may come in pages)
    url, items = f'{HOST}/api/models/{REPO}/tree/{sha}?recursive=true', []
    for _ in range(50):
        page, hdr = get_json(url)
        if not isinstance(page, list):
            raise RuntimeError('unexpected file listing')
        items += page
        m = re.search(r'<([^>]+)>;\s*rel="next"', hdr.get('Link', '') or '')
        if not m:
            break
        url = m.group(1)
        if not url.startswith(f'{HOST}/api/models/{REPO}/tree/'):
            raise RuntimeError('unexpected next-page link in the file listing')
    by_path = {it.get('path'): it for it in items if isinstance(it, dict) and it.get('type') == 'file'}
    want = list(FILES)
    tok = sorted(p for p in by_path if isinstance(p, str) and p.startswith(TOK_DIR))
    if not 5 <= len(tok) <= 9:
        raise RuntimeError(f'tokenizer folder has {len(tok)} files (expected about 7)')
    want += tok
    jobs = []
    for p in want:
        it = by_path.get(p)
        if it is None:
            raise RuntimeError(f'{p} is not in the repository any more')
        if not SAFE.match(p) or '..' in p:
            raise RuntimeError(f'unsafe file name {p!r}')
        lfs = it.get('lfs')
        if lfs:
            kind, digest, size = 'sha256', lfs.get('oid', ''), int(lfs.get('size', -1))
            ok = re.fullmatch(r'[0-9a-f]{64}', digest)
        else:
            kind, digest, size = 'sha1', it.get('oid', ''), int(it.get('size', -1))
            ok = re.fullmatch(r'[0-9a-f]{40}', digest)
        if not ok or size < 0:
            raise RuntimeError(f'{p}: no usable fingerprint in the listing')
        if p in FILES:
            exp = FILES[p]
            if abs(size - exp) > max(0.1 * exp, 4096):
                raise RuntimeError(f'{p} is {size} bytes now, the research notes said about {exp:.0f}; not continuing')
        jobs.append((p, size, kind, digest))
    tok_bytes = sum(s for p, s, _, _ in jobs if p.startswith(TOK_DIR))
    if tok_bytes > 25e6:
        raise RuntimeError(f'tokenizer folder is {tok_bytes / 1e6:.1f} MB (expected about 16 MB)')
    total = sum(s for _, s, _, _ in jobs)
    if not 15.0e9 <= total <= 17.0e9:
        raise RuntimeError(f'total is {total / 1e9:.2f} GB (expected about 16 GB)')
    log(f'{REPO} at commit {sha}: {len(jobs)} files, {total / 1e9:.2f} GB')
    return sha, jobs


def fetch(sha, target, path, size, kind, digest):
    local = os.path.join(target, *path.split('/'))
    os.makedirs(os.path.dirname(local), exist_ok=True)
    if os.path.exists(local):
        if os.path.getsize(local) == size and file_hash(local, kind, size) == digest:
            log(f'{path}: already here and checked')
            return
        log(f'{path}: the existing copy does not match; fetching again')
        os.remove(local)
    part = local + '.part'
    url = f'{HOST}/{REPO}/resolve/{sha}/{urllib.parse.quote(path)}'
    errors = mismatches = 0
    while True:
        n = os.path.getsize(part) if os.path.exists(part) else 0
        if n > size:
            os.remove(part)
            n = 0
        if n == size:
            got = file_hash(part, kind, size)
            if got == digest:
                os.replace(part, local)
                log(f'{path}: {size / 1e6:.1f} MB, fingerprint matches')
                return
            mismatches += 1
            os.remove(part)
            if mismatches >= 2:
                raise RuntimeError(f'{path}: fingerprint does not match twice ({got} vs {digest}); not continuing')
            log(f'{path}: fingerprint does not match; fetching again from the start')
            continue
        wait_while_gaming()
        free = shutil.disk_usage(target).free
        if free - (size - n) < MIN_FREE:
            raise RuntimeError(f'only {free / 1e9:.1f} GB free; {path} needs {(size - n) / 1e9:.1f} GB more and '
                               f'at least {MIN_FREE / 1e9:.0f} GB must stay free')
        hdrs = {'User-Agent': UA}
        if n:
            hdrs['Range'] = f'bytes={n}-'
        t0 = last_check = last_log = time.time()
        n0 = n
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=60) as r:
                if n and r.status == 206:
                    cr = r.headers.get('Content-Range', '')
                    if not cr.startswith(f'bytes {n}-'):
                        raise OSError(f'unexpected Content-Range {cr!r}')
                    mode = 'ab'
                elif r.status == 200:
                    if n:
                        log(f'{path}: the server sent the whole file; starting it again')
                    n = n0 = 0
                    mode = 'wb'
                else:
                    raise OSError(f'HTTP {r.status}')
                with open(part, mode) as f:
                    while True:
                        b = r.read(8 << 20)
                        if not b:
                            break
                        f.write(b)
                        n += len(b)
                        if n > size:
                            raise OSError('more data than expected')
                        now = time.time()
                        if now - last_check > 15:
                            last_check = now
                            if gaming():
                                raise Paused()
                        if now - last_log > 60:
                            last_log = now
                            log(f'{path}: {n / 1e9:.2f} of {size / 1e9:.2f} GB, '
                                f'{(n - n0) / 1e6 / max(now - t0, 1e-3):.0f} MB/s')
            if n < size:
                raise OSError(f'connection ended early at {n} of {size} bytes')
            errors = 0
        except Paused:
            log('Valorant started: download paused')
            continue
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise RuntimeError(f'{path}: HTTP {e.code} (the file may need an account now; not continuing)')
            errors += 1
            log(f'{path}: HTTP {e.code}; trying again ({errors})')
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            errors += 1
            log(f'{path}: {e}; trying again ({errors})')
        if errors:
            if errors > 30:
                raise RuntimeError(f'{path}: too many errors; not continuing')
            time.sleep(min(60, 5 * errors))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    target = os.path.abspath(sys.argv[1])
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
    except (AttributeError, OSError):
        pass
    os.makedirs(target, exist_ok=True)
    sha, jobs = plan(target)
    left = sum(s for p, s, _, _ in jobs if not os.path.exists(os.path.join(target, *p.split('/'))))
    free = shutil.disk_usage(target).free
    if free - left < MIN_FREE:
        raise RuntimeError(f'{left / 1e9:.1f} GB to fetch but only {free / 1e9:.1f} GB free')
    t0 = time.time()
    for job in sorted(jobs, key=lambda j: j[1]):  # small files first: a quick check that everything works
        fetch(sha, target, *job)
    manifest = dict(repo=REPO, commit=sha, checked=time.strftime('%Y-%m-%d %H:%M:%S'),
                    files=[dict(path=p, bytes=s, kind=k, fingerprint=d) for p, s, k, d in jobs])
    tmp = os.path.join(target, 'VERIFIED.json.part')
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(manifest, f, indent=1)
    os.replace(tmp, os.path.join(target, 'VERIFIED.json'))
    log(f'all {len(jobs)} files downloaded and checked in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as e:
        log('STOPPED:', e)
        sys.exit(1)
