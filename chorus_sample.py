"""Render the scored chorus used by the studio listening preview."""
from functools import lru_cache
from pathlib import Path
import wave

import numpy as np
import parselmouth as pm
from parselmouth.praat import call

from audio_demo import speech

RATE = 22050
BEAT = 60 / 104
# Each entry starts on a beat within its two-bar phrase.
HOOK = [(0, 64), (.5, 66), (1, 69), (1.5, 71), (2, 69), (4, 66), (4.75, 64), (5.5, 62)]
PHRASES = [
    ("한 정거장 더, 너랑 더", "한정거장더너랑더", HOOK),
    ("빈자린 둘인데 우린 서 있어", "빈자린두린데우린서이써",
     [(0, 66), (.5, 67), (1, 69), (1.75, 67), (2.25, 66), (3, 64),
      (4, 62), (4.5, 64), (5, 66), (5.75, 64), (6.5, 62)]),
    ("내릴 때를 놓친 척해 줘", "내릴때를노친처캐줘",
     [(0, 64), (.5, 66), (1, 67), (1.5, 69), (2.5, 71), (3, 69),
      (4, 74), (4.75, 71), (5.5, 69)]),
    ("한 정거장 더, 너랑 더", "한정거장더너랑더", HOOK),
]


def frequency(note):
    return 440 * 2 ** ((note - 69) / 12)


@lru_cache(None)
def phoneme(syllable):
    samples, rate = speech(syllable)
    assert rate == RATE
    x = samples.astype(float)
    active = np.flatnonzero(abs(x) > max(35, np.max(abs(x)) * .007))
    x = x[max(0, active[0] - 95):active[-1] + 100]
    return pm.Sound(x / max(abs(x)), RATE)


def sing(syllable, note, seconds):
    source = phoneme(syllable)
    manipulation = call(source, "To Manipulation", .005, 55, 650)
    pitch = call(manipulation, "Extract pitch tier")
    voiced = call(pitch, "Get number of points")
    if not voiced:
        raise ValueError(f"No voiced segment for {syllable}")
    onset = call(pitch, "Get time from index", 1)
    ending = call(pitch, "Get time from index", voiced)
    duration = source.duration
    call(pitch, "Remove points between", 0, duration)
    for t in np.linspace(0, duration, 20):
        bend = -.6 * np.exp(-t/.025) + .10 * np.sin(2*np.pi*4.8*t*seconds/duration)
        call(pitch, "Add point", t, frequency(note + bend))
    call([pitch, manipulation], "Replace pitch tier")
    stretch = call(manipulation, "Extract duration tier")
    # Stretch the voiced nucleus while retaining the attack and coda.
    center = (onset + ending) / 2
    width = max(.025, ending - onset)
    ratio = max(.15, 1 + (seconds - duration) / (.78 * width))
    for pos, value in [(0, 1), (center-.49*width, 1), (center-.29*width, ratio),
                       (center+.29*width, ratio), (center+.49*width, 1), (duration, 1)]:
        call(stretch, "Add point", np.clip(pos, 0, duration), value)
    call([stretch, manipulation], "Replace duration tier")
    x = call(manipulation, "Get resynthesis (overlap-add)").values[0].copy()
    n = round(seconds*RATE)
    x = np.interp(np.linspace(0,len(x)-1,n), np.arange(len(x)), x)
    t = np.arange(n)/RATE
    return x * np.minimum(1,t/.009) * np.minimum(1,(seconds-t)/.035)


def render(path):
    size = round(38 * BEAT * RATE)
    stereo = np.zeros((size, 2))
    voice = np.zeros(size)
    rng = np.random.default_rng(104)

    def add(at, x, pan=0):
        start = round(at*BEAT*RATE)
        end = min(size,start+len(x))
        stereo[start:end] += x[:end-start,None] * np.sqrt([(1-pan)/2,(1+pan)/2])

    def keys(note, beats):
        t = np.arange(round(beats*BEAT*RATE))/RATE
        phase = 2*np.pi*frequency(note)*t
        return (np.sin(phase+.8*np.exp(-4*t)*np.sin(phase*2)) *
                np.minimum(1,t/.008)*np.exp(-2*t)*np.minimum(1,(beats*BEAT-t)/.08))

    chords = [(50,57,61,66), (47,54,57,62), (43,50,54,59), (45,52,55,61)]
    for bar in range(9):
        chord = chords[max(0,bar-1)//2%4]
        for beat in [0, 1.75, 3]:
            for j,note in enumerate(chord):
                add(4*bar+beat+.018*j, .088*keys(note+12, 1.4), (j-1.5)*.33)
        if bar == 0:
            continue
        for beat in [0, 2.5]:
            add(4*bar+beat, .23*keys(chord[0]-12, 1.4))
            t=np.arange(round(RATE*.23))/RATE
            add(4*bar+beat, .25*np.exp(-22*t)*np.sin(2*np.pi*(47*t+1.7*(1-np.exp(-32*t)))))
        for beat in [1,3]:
            t=np.arange(round(RATE*.14))/RATE
            noise=rng.normal(0,1,len(t))
            add(4*bar+beat, .085*np.diff(noise,prepend=0)*np.exp(-42*t), .1)
        for beat in np.arange(.5,4,1):
            t=np.arange(round(RATE*.07))/RATE
            add(4*bar+beat,.035*np.diff(rng.normal(size=len(t)),prepend=0)*np.exp(-80*t),-.4)

    for line, (_, pronunciation, score) in enumerate(PHRASES):
        assert len(pronunciation) == len(score)
        for j,(syllable,(beat,note)) in enumerate(zip(pronunciation,score)):
            end = score[j+1][0] if j+1<len(score) else 7.65
            span = min(end-beat, 1.25 if j+1<len(score) else 2.0)
            vocal = sing(syllable, note, .96 * span * BEAT)
            start = round((4+8*line+beat)*BEAT*RATE)
            voice[start:start+len(vocal)] += vocal
    for delay,level,pan in [(0,.72,0),(.116,.08,-.65),(.191,.06,.65),(.302,.035,.2)]:
        add(delay/BEAT, voice*level, pan)
    stereo = np.tanh(stereo*1.65)
    pcm = np.asarray(stereo * (30000/np.max(abs(stereo))), dtype="<i2")
    with wave.open(str(path),"wb") as output:
        output.setparams((2,2,RATE,0,"NONE","not compressed"))
        output.writeframes(pcm.tobytes())


if __name__ == "__main__":
    render(Path(__file__).resolve().parent/"static"/"one-more-stop.wav")
