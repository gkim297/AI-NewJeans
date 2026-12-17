"""Render bilingual speech and a synthesized chord accompaniment to PCM WAV."""
import ctypes as ct
import io
from pathlib import Path
import re
from threading import Lock
import wave

import numpy as np
from espeakng_loader import get_data_path, get_library_path

_lock = Lock()
_engine = None
_callback_type = ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_short), ct.c_int, ct.c_void_p)


def speech(text):
    global _engine
    chunks = []

    @_callback_type
    def collect(samples, count, events):
        if samples and count:
            chunks.append(ct.string_at(samples, count * 2))
        return 0

    with _lock:
        if _engine is None:
            lib = ct.CDLL(str(get_library_path()))
            directory = Path(get_data_path())
            rate = lib.espeak_Initialize(2, 0, str(directory.parent).encode(), 0)
            if rate <= 0:
                raise RuntimeError("음성 엔진을 시작할 수 없어요.")
            lib.espeak_SetSynthCallback.argtypes = [_callback_type]
            lib.espeak_Synth.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_uint, ct.c_int,
                                         ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_void_p]
            lib.espeak_SetParameter(1, 160, 0)
            _engine = lib, rate
        lib, rate = _engine
        lib.espeak_SetSynthCallback(collect)
        for line in text.splitlines():
            for part in re.findall(r"[가-힣ㄱ-ㅣ]+(?:\s+[가-힣ㄱ-ㅣ]+)*|[^가-힣ㄱ-ㅣ]+", line):
                if not part.strip():
                    continue
                voice = b"ko" if re.search("[가-힣ㄱ-ㅣ]", part) else b"en-us"
                data = part.strip().encode()
                if lib.espeak_SetVoiceByName(voice) or lib.espeak_Synth(
                    data, len(data)+1, 0, 1, 0, 1, None, None
                ):
                    raise RuntimeError("가사를 음성으로 변환하지 못했어요.")
    if not chunks:
        raise RuntimeError("생성한 음성이 비어 있어요.")
    return np.frombuffer(b"".join(chunks), dtype=np.int16), rate


def render_demo(text):
    vocal, rate = speech(text)
    mix = vocal.astype(float) * 0.84
    beat = round(rate * 60 / 92)
    for i, start in enumerate(range(0, len(mix), beat)):
        notes = [(60, 64, 67), (57, 60, 64), (53, 57, 60), (55, 59, 62)][i // 4 % 4]
        t = np.arange(min(beat, len(mix) - start)) / rate
        envelope = np.minimum(t * 50, 1) * np.exp(-5*t) * np.minimum((beat/rate-t)*50, 1)
        for note in notes:
            mix[start:start+len(t)] += 600 * envelope * np.sin(2*np.pi*440*2**((note-69)/12)*t)
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(np.clip(mix, -32768, 32767).astype("<i2").tobytes())
    return out.getvalue()
