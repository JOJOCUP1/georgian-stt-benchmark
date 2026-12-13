"""Offline Georgian ASR benchmark. Never passes reference text to the recognizer."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import threading
import time
import unicodedata

import jiwer
import psutil
import ctranslate2
from faster_whisper import WhisperModel


def normalize(text):
    text = unicodedata.normalize('NFC', text).casefold()
    text = ''.join(' ' if unicodedata.category(c).startswith(('P', 'S')) else c for c in text)
    return ' '.join(text.split())


def score(refs, hyps):
    refs, hyps = [normalize(x) for x in refs], [normalize(x) for x in hyps]
    w = jiwer.process_words(refs, hyps)
    # Per-utterance aggregation: edits cannot align across clip boundaries.
    c = jiwer.process_characters([x.replace(' ', '') for x in refs], [x.replace(' ', '') for x in hyps])
    cs = jiwer.process_characters(refs, hyps)
    return {'wer': w.wer, 'cer_no_spaces': c.cer, 'cer_with_spaces': cs.cer,
            'reference_words': sum(len(x.split()) for x in refs),
            'reference_characters_no_spaces': sum(len(x.replace(' ', '')) for x in refs),
            'word_hits': w.hits, 'word_substitutions': w.substitutions,
            'word_deletions': w.deletions, 'word_insertions': w.insertions,
            'char_substitutions': c.substitutions, 'char_deletions': c.deletions,
            'char_insertions': c.insertions}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--temperature-mode', choices=['fixed', 'fallback'], default='fallback')
    args = p.parse_args()
    model_dir, data_dir, output = map(pathlib.Path, [args.model_dir, args.data_dir, args.output])
    manifest = json.loads((data_dir / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('excluded_from_benchmark'):
        print('Skipped excluded sample: ' + str(manifest['excluded_from_benchmark']), flush=True)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process()
    memory = {'peak_rss_bytes_sampled': proc.memory_info().rss}
    done = threading.Event()
    def sample_memory():
        while not done.wait(.05):
            memory['peak_rss_bytes_sampled'] = max(memory['peak_rss_bytes_sampled'], proc.memory_info().rss)
    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    result = {
        'model': json.loads((model_dir / 'download_manifest.json').read_text(encoding='utf-8')),
        'dataset': {k: v for k, v in manifest.items() if k != 'clips'},
        'machine': {'os': platform.platform(), 'python': platform.python_version(),
                    'cpu': platform.processor(), 'logical_cpus': psutil.cpu_count(),
                    'physical_cpus': psutil.cpu_count(logical=False),
                    'ram_bytes': psutil.virtual_memory().total,
                    'device': 'cpu', 'compute_type': 'int8', 'cpu_threads': args.threads,
                    'num_workers': 1},
        'versions': {x: importlib.metadata.version(x) for x in ['faster-whisper','ctranslate2','av','jiwer','numpy','onnxruntime']},
        'normalization': 'NFC + casefold; Unicode punctuation/symbols to spaces; collapse whitespace; CER removes spaces. No transliteration, stemming, numeric expansion, or term alias correction.',
        'timing': 'perf_counter surrounds transcribe plus full segment generator iteration, including file decode. Model load and downloads separate. Each repeat processes all clips sequentially; no separate warmup. Not streaming end-of-turn latency.',
        'random_seed_reset_each_pass': 42,
        'decoding': {'language': 'ka', 'task': 'transcribe', 'beam_size': 5,
                     'temperature': 0.0 if args.temperature_mode == 'fixed' else [0.0,0.2,0.4,0.6,0.8,1.0], 'condition_on_previous_text': False,
                     'vad_filter': False, 'initial_prompt': None, 'hotwords': None,
                     'word_timestamps': False},
        'runs': []}
    start = time.perf_counter()
    model = WhisperModel(str(model_dir.resolve()), device='cpu', compute_type='int8', cpu_threads=args.threads, num_workers=1, local_files_only=True)
    result['model_load_seconds'] = time.perf_counter() - start
    result['machine']['effective_compute_type'] = model.model.compute_type
    print(f'Loaded {model_dir.name} in {result["model_load_seconds"]:.2f}s', flush=True)
    for repeat in range(args.repeats):
        ctranslate2.set_random_seed(42)
        clips = []
        for row in manifest['clips']:
            audio = data_dir / row['local_file']
            with audio.open('rb') as f:
                sha = hashlib.file_digest(f, 'sha256').hexdigest()
            if sha != row['sha256']:
                raise ValueError(f'Audio checksum mismatch: {audio}')
            t0 = time.perf_counter()
            segments, info = model.transcribe(str(audio), **result['decoding'])
            segments = list(segments)
            elapsed = time.perf_counter() - t0
            hypothesis = ' '.join(s.text.strip() for s in segments)
            ref = row.get('raw_transcription', row['transcription'])
            clip = {'id': row['id'], 'file': row['local_file'], 'sha256': sha,
                    'duration_seconds': row['duration_seconds'], 'inference_seconds': elapsed,
                    'rtf': elapsed/row['duration_seconds'], 'reference': ref,
                    'hypothesis': hypothesis, 'metrics': score([ref], [hypothesis]),
                    'segments': [{'start': s.start, 'end': s.end, 'text': s.text,
                                  'avg_logprob': s.avg_logprob, 'no_speech_prob': s.no_speech_prob,
                                  'temperature': s.temperature, 'compression_ratio': s.compression_ratio} for s in segments]}
            clips.append(clip)
            partial = dict(result)
            partial['status'] = 'incomplete; checkpoint after a finished clip'
            partial['partial_pass'] = {'repeat': repeat + 1, 'clips': clips}
            output.with_suffix('.partial.json').write_text(json.dumps(partial, ensure_ascii=False, indent=2), encoding='utf-8')
            print(json.dumps({'repeat': repeat + 1, 'clip': row['id'], 'seconds': round(elapsed,2), 'wer': round(clip['metrics']['wer'],4)}, ensure_ascii=True), flush=True)
        duration = sum(c['duration_seconds'] for c in clips)
        elapsed = sum(c['inference_seconds'] for c in clips)
        run = {'repeat': repeat + 1, 'label': 'first pass after model load' if repeat == 0 else 'warm repeat',
               'clips': clips, 'audio_seconds': duration, 'inference_seconds': elapsed,
               'rtf': elapsed/duration, 'metrics': score([c['reference'] for c in clips], [c['hypothesis'] for c in clips])}
        result['runs'].append(run)
        result['memory'] = memory.copy()
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({k:v for k,v in run.items() if k != 'clips'}), flush=True)
    done.set()
    sampler.join()
    result['memory'] = memory
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
