"""Prepare a natural Georgian technology-vocabulary corpus control (no ASR).

Ten recordings, ten distinct source sentences, fixed by transcript/topic and
dataset order before any ASR on this set. Not a continuous interview answer.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
NORM = ROOT / 'data/fleurs_technology'
RAW = NORM / 'originals'
ROWS = [0, 32, 57, 65, 84, 86, 89, 142, 156, 165]
for folder in [NORM, RAW]:
    folder.mkdir(parents=True, exist_ok=True)
all_rows = []
for page in sorted(ROOT.glob('fleurs-validation-page*.json')):
    all_rows.extend(json.loads(page.read_text(encoding='utf-8-sig'))['rows'])
if not all_rows:
    for offset in [0, 100]:
        url=f'https://datasets-server.huggingface.co/rows?dataset=google%2Ffleurs&config=ka_ge&split=validation&offset={offset}&length=100'
        with urllib.request.urlopen(url, timeout=120) as response:
            all_rows.extend(json.load(response)['rows'])
selected = [next(row for row in all_rows if row['row_idx'] == idx) for idx in ROWS]
assert [r['row']['id'] for r in selected] == [1529,1522,1573,1552,1548,1547,1655,1517,1535,1521], 'Source row identities changed'

def fetch(item):
    idx, row = item['row_idx'], item['row']
    file = RAW / f'validation_{idx:03d}.wav'
    if not file.exists():
        urllib.request.urlretrieve(row['audio'][0]['src'], file)
    return file

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(fetch, selected))

base = {
    'dataset': 'google/fleurs natural Georgian technology sentences',
    'config': 'ka_ge', 'split': 'validation',
    'revision': '70bb2e84b976b7e960aa89f1c648e09c59f894dd',
    'source': 'https://huggingface.co/datasets/google/fleurs',
    'license': 'CC-BY-4.0',
    'selection': 'Searched all 409 validation references for technology-related words, then manually reviewed the matching topics. Selected ten distinct sentence IDs (first occurrence of each in dataset order), then retained dataset row order. Fixed before any ASR on this set; no selection by recognition accuracy.',
    'selected_rows': ROWS,
    'reference_topics': {'1529':'Ring consumer-technology company founder and doorbell', '1522':'virtual technology', '1573':'satellite versus mobile telephone', '1552':'website and graphics', '1548':'satellite phone connection', '1547':'nuclear power station report', '1655':'internet', '1517':'artificial intelligence and automation', '1535':'satellite radar and controllers', '1521':'satellite signal relay'},
    'limitations': ['Read human speech, not spontaneous candidate conversation',
        'Ten distinct reference sentence IDs, but speaker identities are not supplied',
        'All source records label gender female; distinct speaker IDs are not provided',
        'Broad technology vocabulary including consumer-technology company and nuclear-power reporting; not software-engineering interview content or English code-switching',
        'Dataset references not independently manually verified against audio'],
    'clips': []}
raw_manifest = dict(base, clips=[])
norm_manifest = dict(base, clips=[])
norm_manifest['preprocessing'] = {'operation':'Per-clip peak normalization to 0.9 in float64, then PCM16', 'target_peak':0.9, 'other_processing':'none; no trimming, resampling, denoising, compression or silence insertion', 'selection_timing':'fixed before any ASR on this set'}
norm_manifest['overlap_with_general_baseline'] = {'rows': [0], 'sentence_ids':[1529], 'seconds':15.24, 'note':'The Ring sentence is also in the first11 general-speech baseline; do not pool these sets as independent utterances.'}
raw_audio, norm_audio = [], []
for item in selected:
    idx, row = item['row_idx'], item['row']
    file = RAW / f'validation_{idx:03d}.wav'
    x, rate = sf.read(file, dtype='float64')
    assert rate == 16000 and x.ndim == 1 and len(x) == row['num_samples']
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x*x)))
    clip = {'id': row['id'], 'row_idx':idx, 'local_file':file.name,
        'original_filename':row['path'].split('/')[-1],
        'source_rows_api':f'https://datasets-server.huggingface.co/rows?dataset=google%2Ffleurs&config=ka_ge&split=validation&offset={idx}&length=1',
        'transcription':row['transcription'], 'raw_transcription':row['raw_transcription'],
        'num_samples':len(x), 'duration_seconds':len(x)/rate,
        'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
        'original_peak':peak, 'original_rms':rms,
        'original_peak_dbfs':float(20*np.log10(peak)),
        'original_rms_dbfs':float(20*np.log10(rms)), 'gender':row['gender']}
    raw_manifest['clips'].append(clip)
    gain = 0.9/peak
    out = NORM / file.name
    sf.write(out, x*gain,rate,subtype='PCM_16')
    normalized,_ = sf.read(out,dtype='int16')
    nclip=dict(clip,source_sha256=clip['sha256'],sha256=hashlib.sha256(out.read_bytes()).hexdigest(),gain_linear=gain,gain_db=float(20*np.log10(gain)),clipped_samples=0,subtype='PCM_16')
    norm_manifest['clips'].append(nclip)
    raw_audio.append(x)
    norm_audio.append(normalized)
for folder,manifest,audio,subtype in [(RAW,raw_manifest,raw_audio,'FLOAT'),(NORM,norm_manifest,norm_audio,'PCM_16')]:
    combined=folder/'fleurs_technology_115_98s.wav'
    sf.write(combined,np.concatenate(audio),16000,subtype=subtype)
    manifest['combined']={'local_file':combined.name,'sha256':hashlib.sha256(combined.read_bytes()).hexdigest(),'duration_seconds':sum(c['duration_seconds'] for c in manifest['clips'])}
    (folder/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (folder/'reference.txt').write_text('\n'.join(c['raw_transcription'] for c in manifest['clips'])+'\n',encoding='utf-8')
    print(json.dumps({'folder':str(folder),'clips':len(manifest['clips']),'seconds':manifest['combined']['duration_seconds'],'combined_sha256':manifest['combined']['sha256']},indent=2))
