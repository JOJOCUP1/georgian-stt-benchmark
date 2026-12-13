"""Deterministically peak-normalize the fixed FLEURS clips for a level control.

No denoising, compression, trimming, resampling, or transcript changes. Uses
float64 arithmetic for gain, then writes mono 16 kHz PCM16 WAV. Original files
are SHA256-verified and never modified. The 0.9 target was fixed before running
ASR on normalized audio, after inspecting unexpectedly quiet original files.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument('--source-dir', type=Path, default=ROOT / 'data/fleurs')
p.add_argument('--output-dir', type=Path, default=ROOT / 'data/fleurs_normalized')
args = p.parse_args()
if args.source_dir.resolve() == args.output_dir.resolve():
    raise ValueError('The output must be different from the original input directory')
args.output_dir.mkdir(parents=True, exist_ok=True)
source_manifest = json.loads((args.source_dir / 'manifest.json').read_text(encoding='utf-8-sig'))
manifest = {k: v for k, v in source_manifest.items() if k != 'clips'}
manifest['dataset'] = 'google/fleurs ka_ge validation, fixed peak-normalized control'
manifest['source_manifest_sha256'] = hashlib.sha256((args.source_dir / 'manifest.json').read_bytes()).hexdigest()
manifest['preprocessing'] = {
    'operation': 'Each clip multiplied by 0.9 / its original absolute peak; float64 arithmetic, output PCM16',
    'target_peak': 0.9,
    'target_peak_dbfs': float(20 * np.log10(0.9)),
    'output_sample_rate': 16000,
    'output_channels': 1,
    'output_subtype': 'PCM_16',
    'source_untouched': True,
    'other_processing': 'none; no trimming, denoising, compression, resampling, or silence insertion',
    'decision_timing': 'Chosen after original ASR failure and inspecting levels, before any normalized-audio ASR',
    'limitation': 'Exploratory diagnostic control, not an independently preregistered primary test; gain also increases noise'
}
manifest['clips'] = []
combined = []
for clip in source_manifest['clips']:
    src = args.source_dir / clip['local_file']
    source_bytes = src.read_bytes()
    assert hashlib.sha256(source_bytes).hexdigest() == clip['sha256'], f'Original checksum mismatch: {src}'
    signal, sample_rate = sf.read(src, dtype='float64')
    assert signal.ndim == 1 and sample_rate == 16000
    assert len(signal) == clip['num_samples']
    peak = float(np.max(np.abs(signal)))
    rms = float(np.sqrt(np.mean(signal ** 2)))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError(f'Invalid or silent audio: {src}')
    gain = 0.9 / peak
    normalized = signal * gain
    assert np.max(np.abs(normalized)) < 1.0
    out = args.output_dir / clip['local_file']
    sf.write(out, normalized, sample_rate, subtype='PCM_16', format='WAV')
    encoded, encoded_rate = sf.read(out, dtype='int16')
    combined.append(encoded)
    row = dict(clip)
    row['source_sha256'] = clip['sha256']
    row['sha256'] = hashlib.sha256(out.read_bytes()).hexdigest()
    row['original_peak'] = peak
    row['original_rms'] = rms
    row['original_peak_dbfs'] = float(20 * np.log10(peak))
    row['original_rms_dbfs'] = float(20 * np.log10(rms))
    row['gain_linear'] = gain
    row['gain_db'] = float(20 * np.log10(gain))
    row['normalized_pcm16_peak'] = float(np.max(np.abs(encoded.astype('float64'))) / 32768)
    row['source_subtype'] = sf.info(src).subtype
    row['clipped_samples'] = 0
    manifest['clips'].append(row)

combined_file = args.output_dir / 'fleurs_georgian_117_96s_normalized.wav'
sf.write(combined_file, np.concatenate(combined), 16000, subtype='PCM_16', format='WAV')
manifest['combined_audio'] = {'local_file': combined_file.name,
    'sha256': hashlib.sha256(combined_file.read_bytes()).hexdigest(),
    'duration_seconds': sum(c['duration_seconds'] for c in manifest['clips'])}
(args.output_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
(args.output_dir / 'reference.txt').write_bytes((args.source_dir / 'reference.txt').read_bytes())
print(json.dumps({'output_dir': str(args.output_dir), 'clips': len(manifest['clips']),
    'seconds': manifest['combined_audio']['duration_seconds'],
    'original_peak_dbfs_range': [min(c['original_peak_dbfs'] for c in manifest['clips']), max(c['original_peak_dbfs'] for c in manifest['clips'])],
    'gain_db_range': [min(c['gain_db'] for c in manifest['clips']), max(c['gain_db'] for c in manifest['clips'])]}, indent=2))
