"""Isolate default temperature fallback on the same normalized Georgian clip."""
import hashlib
import importlib.metadata
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ctranslate2
from faster_whisper import WhisperModel
from run_benchmark import score

OUT = ROOT / 'diagnostics'
manifest = json.loads((ROOT / 'data/fleurs_normalized/manifest.json').read_text(encoding='utf-8'))
row = manifest['clips'][2]
audio = ROOT / 'data/fleurs_normalized' / row['local_file']
settings = {'language': 'ka', 'task': 'transcribe', 'beam_size': 5, 'temperature': (0.0,0.2,0.4,0.6,0.8,1.0), 'condition_on_previous_text': False, 'vad_filter': False, 'initial_prompt': None, 'hotwords': None, 'word_timestamps': False}
ctranslate2.set_random_seed(42)
start = time.perf_counter()
model = WhisperModel(str(ROOT / 'models/large-v3-turbo'), device='cpu', compute_type='int8', cpu_threads=8, num_workers=1, local_files_only=True)
load_seconds = time.perf_counter()-start
print(f'Loaded model in {load_seconds:.2f}s', flush=True)
start = time.perf_counter()
segments, info = model.transcribe(str(audio), **settings)
segments = list(segments)
elapsed = time.perf_counter()-start
hypothesis = ' '.join(s.text.strip() for s in segments)
result = {'purpose': 'Diagnostic only: default fallback versus scalar temperature zero on same normalized third FLEURS clip', 'random_seed':42, 'model':json.loads((ROOT / 'models/large-v3-turbo/download_manifest.json').read_text(encoding='utf-8')), 'device':'cpu','compute_type':model.model.compute_type,'cpu_threads':8,'decoding':settings,'versions':{x:importlib.metadata.version(x) for x in ['faster-whisper','ctranslate2','av','numpy','tokenizers']},'input':row,'file':str(audio.relative_to(ROOT)),'sha256':hashlib.sha256(audio.read_bytes()).hexdigest(),'model_load_seconds':load_seconds,'inference_seconds':elapsed,'hypothesis':hypothesis,'metrics':score([row['raw_transcription']],[hypothesis]),'segments':[{'start':s.start,'end':s.end,'text':s.text,'tokens':s.tokens,'avg_logprob':s.avg_logprob,'no_speech_prob':s.no_speech_prob,'compression_ratio':s.compression_ratio,'temperature':s.temperature} for s in segments]}
(OUT/'turbo_fallback_control_rerun.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'hypothesis':hypothesis,'metrics':result['metrics'],'inference_seconds':elapsed,'selected_temperatures':[s.temperature for s in segments],'compression_ratios':[s.compression_ratio for s in segments]},ensure_ascii=True),flush=True)
