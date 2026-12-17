"""Optional CPU singing synthesis from the user's local CHiAKi v1.8.1 bank."""
import json
import math
from pathlib import Path
import re
from threading import Lock

import numpy as np

HOP = 512
RATE = 44100
DT = HOP / RATE
LOCK = Lock()
VOWELS = set("a ae ya yae eo e yeo ye o wa wae oe yo u wo we wi yu eu ui i".split())


def validate_score(body):
    if not isinstance(body, dict) or type(body.get("melody")) is not int or body["melody"] not in (0, 1):
        raise ValueError("멜로디를 확인해 주세요.")
    rows = body.get("score")
    if not isinstance(rows, list) or len(rows) != 4:
        raise ValueError("네 줄의 악보가 필요해요.")
    for row in rows:
        if not isinstance(row, list) or not 1 <= len(row) <= 24:
            raise ValueError("각 줄에는 한글 1~24음절을 넣어 주세요.")
        end = 0
        for event in row:
            if not isinstance(event, list) or len(event) != 4:
                raise ValueError("음표 형식이 잘못됐어요.")
            ch, pitch, at, length = event
            if not isinstance(ch, str) or not re.fullmatch("[가-힣]", ch):
                raise ValueError("가창 음절을 한글로 입력해 주세요.")
            if not all(type(x) in (int, float) and math.isfinite(x) for x in (pitch, at, length)):
                raise ValueError("음표에 숫자가 필요해요.")
            if not (45 <= pitch <= 84 and end-1e-6 <= at and .06 <= length and at+length <= 8):
                raise ValueError("음표 길이나 음역을 확인해 주세요.")
            end = at+length
    return rows, 60 / (104, 96)[body["melody"]]


class NeuralSinger:
    def __init__(self, directory):
        import onnxruntime as ort
        root = Path(directory)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        def load(path):
            return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.acoustic = load(root/"files/acoustic.onnx")
        self.vocoder = load(root/"dsvocoder/chiaki_vocoder_2026.12.1.onnx")
        self.ids = json.loads((root/"files/phonemes.json").read_text("utf8"))
        self.speaker = np.fromfile(root/"embeds/chiaki.emb", dtype="<f4")
        dictionary = (root/"dsdur/dsdict-ko.yaml").read_text("utf8")
        self.lexicon = {k:v.split(", ") for k,v in re.findall(r"grapheme: ([가-힣]), phonemes: \[([^\]]+)\]", dictionary)}

    def phrase(self, row, beat):
        size = math.ceil(8 * beat / DT)
        f0 = np.zeros(size, dtype="f")
        ids, langs, durations = [], [], []
        def add(phone, frames):
            if frames:
                ids.append(self.ids[phone])
                langs.append(8 if phone.startswith("ko/") else 0)
                durations.append(frames)
        for ch, pitch, at, length in row:
            start, stop = round(at*beat/DT), round((at+length)*beat/DT)
            add("SP", start-sum(durations))
            span = stop-start
            phones = self.lexicon[ch]
            # Hold the vowel nucleus. Allocate short attacks, glides, and releases.
            nucleus = next((i for i,p in enumerate(phones) if p.split("/")[-1] in VOWELS), len(phones)//2)
            short = min(4, max(1,span//(len(phones)+3)))
            lengths = [short]*len(phones)
            lengths[nucleus] = span - short*(len(phones)-1)
            for phone, frames in zip(phones, lengths): add(phone, frames)
            t = np.arange(span)*DT
            offset = -.4*np.exp(-t/.04)+.11*np.sin(2*np.pi*5*t)*np.minimum(1,t/.25)
            f0[start:stop] = 440*2**((pitch-69+offset)/12)
        add("SP", size-sum(durations))
        def sequence(x): return np.asarray([x], dtype=np.int64)
        def constant(x): return np.full((1,size),x,dtype="f")
        inputs = dict(tokens=sequence(ids), languages=sequence(langs), durations=sequence(durations),
                      f0=f0[None,:], gender=constant(0), velocity=constant(1), breathiness=constant(-65),
                      tension=constant(0), spk_embed=np.tile(self.speaker,(1,size,1)),
                      steps=np.array(20,dtype=np.int64), depth=np.array(.3,dtype="f"))
        mel = self.acoustic.run(None,{i.name:inputs[i.name] for i in self.acoustic.get_inputs()})[0]
        samples = self.vocoder.run(None,{"mel":mel,"f0":f0[None,:]})[0].reshape(-1)
        kernel = .46*np.sinc(.46*np.arange(-48,49))*np.hanning(97)
        return np.convolve(samples,kernel/kernel.sum(),"same")[::2]

    def render(self, rows, beat):
        output = np.zeros(math.ceil(38*beat*22050), dtype="<f4")
        for index,row in enumerate(rows):
            audio = self.phrase(row,beat)
            start = round((4+index*8)*beat*22050)
            size = min(len(audio),round(8*beat*22050))
            output[start:start+size] = audio[:size]
        peak = float(np.max(abs(output)))
        if not math.isfinite(peak) or peak < .001:
            raise RuntimeError("음성 합성 결과를 확인해 주세요.")
        return (output * (.87/peak)).astype("<f4").tobytes()
