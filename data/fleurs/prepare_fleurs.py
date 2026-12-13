"""Reproduce the 117.96-second FLEURS Georgian smoke-test input.

Usage: python prepare_fleurs.py
Standard-library only. Existing WAVs are SHA256-verified; missing WAVs are fetched
from Hugging Face's public dataset viewer (fresh signed URLs). Source references
and original IDs are in manifest.json. Concatenation inserts no silence and
preserves original float32 PCM samples exactly.
"""
import hashlib
import json
import pathlib
import struct
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8-sig'))
rows = None
payloads = []
fmt = None
total_frames = 0

def chunks(wav):
    assert wav[:4] == b'RIFF' and wav[8:12] == b'WAVE'
    pos = 12
    result = {}
    while pos + 8 <= len(wav):
        name, length = struct.unpack_from('<4sI', wav, pos)
        result[name] = wav[pos + 8:pos + 8 + length]
        pos += 8 + length + length % 2
    return result

for clip in manifest['clips']:
    file = ROOT / clip['local_file']
    if not file.exists():
        if rows is None:
            with urllib.request.urlopen(manifest['rows_api'], timeout=180) as response:
                rows = json.load(response)['rows']
        source = next(r['row'] for r in rows if r['row_idx'] == clip['row_idx'])
        assert source['id'] == clip['id'], 'Dataset row identity changed'
        assert source['num_samples'] == clip['num_samples'], 'Dataset length changed'
        urllib.request.urlretrieve(source['audio'][0]['src'], file)
    wav = file.read_bytes()
    assert hashlib.sha256(wav).hexdigest() == clip['sha256'], f'Checksum mismatch: {file}'
    parts = chunks(wav)
    if fmt is None:
        fmt = parts[b'fmt ']
    assert parts[b'fmt '] == fmt, 'Audio format differs between clips'
    format_tag, channels, rate, _, block_align, bits = struct.unpack_from('<HHIIHH', fmt)
    assert (format_tag, channels, rate, block_align, bits) == (3, 1, 16000, 4, 32)
    assert len(parts[b'data']) // block_align == clip['num_samples']
    payloads.append(parts[b'data'])
    total_frames += clip['num_samples']

data = b''.join(payloads)
body = (b'WAVE' + b'fmt ' + struct.pack('<I', len(fmt)) + fmt
        + b'fact' + struct.pack('<II', 4, total_frames)
        + b'data' + struct.pack('<I', len(data)) + data)
combined = b'RIFF' + struct.pack('<I', len(body)) + body
out = ROOT / 'fleurs_georgian_117_96s.wav'
out.write_bytes(combined)
(ROOT / 'reference.txt').write_text('\n'.join(c['raw_transcription'] for c in manifest['clips']) + '\n', encoding='utf-8')
print(json.dumps({'file': str(out), 'seconds': total_frames / 16000,
                  'sha256': hashlib.sha256(combined).hexdigest(),
                  'clips': len(payloads)}, indent=2))
