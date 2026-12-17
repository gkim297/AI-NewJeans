# 〈한 정거장 더〉 보컬 비교

두 파일은 첫 줄 “한 정거장 더, 너랑 더”를 같은 104 BPM 악보로 부른 무반주 훅입니다. 8음절의 시작 시점과 음표, 쉼표를 맞추고 유성 구간의 평균 음량을 보정했습니다.

- **legacy.wav** — 기존 프로젝트의 eSpeak NG 한국어 음성에 Praat의 PSOLA 재합성을 적용했습니다.
- **chiaki.wav** — Vocal: CHiAKi (DiffSinger). Suzukaze Chiaki의 음성으로 만든 CHiAKi v1.8.1에 한국어 발음 사전을 적용했습니다. 20스텝 음향 추론과 기본 chiaki_vocoder 2026.12.1을 CPU에서 실행했습니다. [공식 모델과 이용 조건](https://huggingface.co/chiakic/chiaki-diffsinger)

두 파일 모두 22.05 kHz, 16비트 모노 WAV입니다. 배포물에는 렌더링한 오디오만 포함합니다.
