"""Generate a clearly synthetic English stress-test, with no system install.

Reproduce from this bundle's root:
  python -m pip install espeakng-loader==0.2.4
  python diagnostics/synthesize_english_control.py --rate 165

eSpeak API definitions: https://github.com/espeak-ng/espeak-ng/blob/master/src/include/espeak-ng/speak_lib.h
"""
import argparse
import ctypes as C
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import wave

import espeakng_loader

parser = argparse.ArgumentParser()
ROOT = Path(__file__).resolve().parent
parser.add_argument("--rate", type=int, default=165)
parser.add_argument("--input", type=Path, default=ROOT / "english_reference.txt")
parser.add_argument("--output", type=Path, default=ROOT / "english.wav")
args = parser.parse_args()

lib = espeakng_loader.load_library()
if lib is None:
    raise RuntimeError("Could not load bundled eSpeak NG library")
lib.espeak_Initialize.argtypes = [C.c_int, C.c_int, C.c_char_p, C.c_int]
lib.espeak_Initialize.restype = C.c_int
lib.espeak_SetVoiceByName.argtypes = [C.c_char_p]
lib.espeak_SetVoiceByName.restype = C.c_int
lib.espeak_SetParameter.argtypes = [C.c_int, C.c_int, C.c_int]
lib.espeak_SetParameter.restype = C.c_int
lib.espeak_Info.argtypes = [C.POINTER(C.c_char_p)]
lib.espeak_Info.restype = C.c_char_p
lib.espeak_Synth.argtypes = [C.c_void_p, C.c_size_t, C.c_uint, C.c_int, C.c_uint, C.c_uint, C.POINTER(C.c_uint), C.c_void_p]
lib.espeak_Synth.restype = C.c_int
lib.espeak_Terminate.argtypes = []
lib.espeak_Terminate.restype = C.c_int

sample_rate = lib.espeak_Initialize(2, 0, str(Path(espeakng_loader.get_data_path()).parent).encode("utf-8"), 0x8000)
if sample_rate <= 0:
    raise RuntimeError(f"Initialize failed: {sample_rate}")
assert lib.espeak_SetVoiceByName(b"en") == 0, "English voice unavailable"
assert lib.espeak_SetParameter(1, args.rate, 0) == 0
chunks = []
callback_type = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.c_void_p)

@callback_type
def receive_samples(samples, count, events):
    if samples and count > 0:
        chunks.append(C.string_at(samples, count * 2))
    return 0

lib.espeak_SetSynthCallback.argtypes = [callback_type]
lib.espeak_SetSynthCallback.restype = None
lib.espeak_SetSynthCallback(receive_samples)
version = lib.espeak_Info(None).decode("utf-8")
reference = args.input.read_text(encoding="utf-8-sig").strip()
text_bytes = reference.encode("utf-8") + b"\0"
text_buffer = C.create_string_buffer(text_bytes)
start = time.perf_counter()
result = lib.espeak_Synth(text_buffer, len(text_bytes), 0, 1, 0, 1, None, None)
elapsed = time.perf_counter() - start
if result != 0:
    raise RuntimeError(f"Synthesis failed: {result}")
pcm = b"".join(chunks)
args.output.parent.mkdir(parents=True, exist_ok=True)
with wave.open(str(args.output), "wb") as output:
    output.setnchannels(1)
    output.setsampwidth(2)
    output.setframerate(sample_rate)
    output.writeframes(pcm)
lib.espeak_Terminate()
manifest = {
    "task": "English synthetic diagnostic positive control",
    "reference": str(args.input),
    "reference_word_count_whitespace": len(reference.split()),
    "wav": str(args.output),
    "sha256_wav": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    "sha256_reference": hashlib.sha256(args.input.read_bytes()).hexdigest(),
    "engine": "eSpeak NG",
    "engine_version": version,
    "loader": "espeakng-loader",
    "loader_version": importlib.metadata.version("espeakng-loader"),
    "voice": "en",
    "sample_rate": sample_rate,
    "channels": 1,
    "sample_width_bytes": 2,
    "frames": len(pcm) // 2,
    "duration_seconds": len(pcm) / 2 / sample_rate,
    "synthesis_seconds_excluding_load": elapsed,
    "rate_parameter_nominal_words_per_minute": args.rate,
    "parameters": {"output_mode": 2, "buffer_length_ms": 0, "initialize_options": 32768, "voice": "en", "rate": args.rate, "position": 0, "position_type": 1, "end_position": 0, "flags_utf8": 1, "other_speech_parameters": "engine defaults"},
    "postprocessing": "none; no time stretching or inserted silence",
    "limitations": ["Robotic formant synthesis, not natural English candidate speech", "Original English text, without phonetic spelling substitutions", "Script is an intended spoken reference; synthesis pronunciation itself has not been human verified"],
    "sources": ["https://github.com/espeak-ng/espeak-ng", "https://github.com/espeak-ng/espeak-ng/blob/master/docs/languages.md", "https://pypi.org/project/espeakng-loader/0.2.4/"],
    "engine_license": "GPL-3.0-or-later",
    "command": f"python diagnostics/synthesize_english_control.py --rate {args.rate}",
}
args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(manifest, ensure_ascii=True, indent=2))
