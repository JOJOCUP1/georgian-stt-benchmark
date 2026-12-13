"""Diagnostic controls: identical decoding with small CPU int8 vs float32."""
import gc
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from run_benchmark import score

OUT = ROOT / 'diagnostics'
OUT.mkdir(exist_ok=True)
english = (OUT / 'english_reference.txt').read_text(encoding='utf-8').strip()
english_meta = json.loads((OUT / 'english.manifest.json').read_text(encoding='utf-8'))
assert hashlib.sha256((OUT / 'english.wav').read_bytes()).hexdigest() == english_meta['sha256_wav']
manifest = json.loads((ROOT / 'data/fleurs/manifest.json').read_text(encoding='utf-8'))
row = manifest['clips'][2]
cases = [
    {'id': 'english_espeak_control', 'audio': OUT / 'english.wav', 'language': 'en', 'reference': english},
    {'id': 'georgian_fleurs_002', 'audio': ROOT / 'data/fleurs' / row['local_file'], 'language': 'ka', 'reference': row['raw_transcription']},
]
settings = {'task': 'transcribe', 'beam_size': 5, 'temperature': 0.0, 'condition_on_previous_text': False, 'vad_filter': False, 'initial_prompt': None, 'hotwords': None, 'word_timestamps': False}
result = {'purpose': 'Diagnostic only; control of compute_type, not a new benchmark corpus', 'model': 'Systran/faster-whisper-small', 'revision': json.loads((ROOT / 'models/small/download_manifest.json').read_text())['revision'], 'device': 'cpu', 'cpu_threads': 8, 'num_workers': 1, 'decoding': settings, 'versions': {x: importlib.metadata.version(x) for x in ['faster-whisper', 'ctranslate2', 'av', 'numpy', 'tokenizers']}, 'platform': platform.platform(), 'runs': []}
dest = OUT / 'small_int8_float32_controls_rerun.json'
for compute in ['int8', 'float32']:
    started = time.perf_counter()
    model = WhisperModel(str(ROOT / 'models/small'), device='cpu', compute_type=compute, cpu_threads=8, num_workers=1, local_files_only=True)
    load_seconds = time.perf_counter() - started
    print(f'Loaded {compute}: {load_seconds:.2f}s', flush=True)
    for case in cases:
        native, sr = sf.read(case['audio'], dtype='float32')
        decoded = decode_audio(str(case['audio']))
        started = time.perf_counter()
        segments, info = model.transcribe(str(case['audio']), language=case['language'], **settings)
        segments = list(segments)
        seconds = time.perf_counter() - started
        hypothesis = ' '.join(s.text.strip() for s in segments)
        run = {'id': case['id'], 'compute_type': compute, 'effective_compute_type': model.model.compute_type, 'model_load_seconds': load_seconds, 'audio_file': str(case['audio'].relative_to(ROOT)), 'sha256': hashlib.sha256(case['audio'].read_bytes()).hexdigest(), 'reference': case['reference'], 'hypothesis': hypothesis, 'duration_seconds': len(native) / sr, 'sample_rate': sr, 'peak': float(np.max(np.abs(native))), 'rms': float(np.sqrt(np.mean(native * native))), 'decoded_peak': float(np.max(np.abs(decoded))), 'decoded_rms': float(np.sqrt(np.mean(decoded * decoded))), 'inference_seconds': seconds, 'metrics': score([case['reference']], [hypothesis]), 'segments': [{'text':s.text, 'start':s.start, 'end':s.end, 'tokens':s.tokens, 'avg_logprob':s.avg_logprob, 'no_speech_prob':s.no_speech_prob, 'compression_ratio':s.compression_ratio} for s in segments]}
        result['runs'].append(run)
        dest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({k:run[k] for k in ['id', 'compute_type', 'hypothesis', 'inference_seconds', 'metrics']}, ensure_ascii=True), flush=True)
    del model
    gc.collect()
print(f'Finished; results saved to {dest}', flush=True)
