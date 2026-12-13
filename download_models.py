import concurrent.futures, hashlib, json, pathlib, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
FILES = ['config.json', 'model.bin', 'tokenizer.json', 'vocabulary.json', 'vocabulary.txt', 'preprocessor_config.json']

def download_model(repo, name, revision):
    folder = ROOT / 'models' / name
    folder.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen('https://huggingface.co/api/models/' + repo + '/revision/' + revision, timeout=60) as r:
        info = json.load(r)
    if info['sha'] != revision:
        raise ValueError('Model repository resolved to an unexpected revision')
    expected = json.loads((ROOT / 'model_manifests' / (name + '.json')).read_text(encoding='utf-8'))
    expected_hashes = {entry['name']: entry['sha256'] for entry in expected['files']}
    available = {x['rfilename'] for x in info['siblings']}
    start = time.perf_counter()
    entries = []
    for filename in FILES:
        if filename not in available:
            continue
        dest = folder / filename
        url = f'https://huggingface.co/{repo}/resolve/{revision}/{filename}?download=true'
        if not dest.exists():
            print(f'Downloading {name}/{filename}', flush=True)
            temp = dest.with_suffix(dest.suffix + '.part')
            with urllib.request.urlopen(url, timeout=120) as response, temp.open('wb') as out:
                while chunk := response.read(4 * 1024 * 1024):
                    out.write(chunk)
            temp.replace(dest)
        with dest.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        if digest != expected_hashes[filename]:
            raise ValueError(f'Model checksum mismatch: {dest}')
        entries.append({'name': filename, 'bytes': dest.stat().st_size, 'sha256': digest, 'url': url})
    manifest = {'repo': repo, 'revision': revision, 'files': entries, 'download_and_hash_seconds': time.perf_counter()-start}
    (folder / 'download_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({'model': name, 'revision': revision, 'seconds': manifest['download_and_hash_seconds']}), flush=True)

if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(download_model, repo, name, revision) for repo, name, revision in [
            ('Systran/faster-whisper-small', 'small', '536b0662742c02347bc0e980a01041f333bce120'),
            ('dropbox-dash/faster-whisper-large-v3-turbo', 'large-v3-turbo', '0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf')]]
        for job in jobs:
            job.result()
