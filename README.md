# AI NewJeans

Based on 100+ textual corpus of kpop albums published since 2017, AI NewJeans' ML engine first generates its new lyric through RNN & LSTM modelling, then creates a corresponding mp3 audio file with the voice cover of NewJeans' vocals through TTS (Text-to-Speech) generation, and Aubio audio processing & alignment tool.



- Data Source: Utilizing a diverse textual corpus from 100+ kpop albums released since 2017.
- Lyric Generation: Powered by RNN and LSTM models, the AI generates original kpop-style lyrics.
- Vocal Synthesis: Employing Text-to-Speech (TTS) technology, the lyrics are converted into NewJeans' synthetic vocals.
- Voice Authenticity: The TTS-generated vocals are meticulously fine-tuned to capture NewJeans' unique vocal character.
- Audio Processing: The integration of the Aubio audio processing and alignment tool ensures seamless vocal-track synchronization.
- Final Output: The result is a high-quality MP3 audio file where NewJeans' voice brings to life the AI-generated lyrics.
- Creative Fusion: This process showcases an innovative blend of AI and human-like creativity, pushing the boundaries of kpop music production.
- Usage: The generated audio files can be used for demos, experimentation, or creative inspiration in music production.

To start program type the following command in terminal (make sure node.js & npm environments are pre-installed):
```shell-session
cd path\to\ai-lyrics-generator
```
Then,
```shell-session
npm start
```


![newjeans_ditto_album_cover__1_by_lealbum_dflo1i4-pre](https://github.com/gkim297/AI-NewJeans/assets/70546406/320c9911-9c76-425a-8e34-76c89b9f4db5)


@image credit to LEAlbum


## 후렴 스튜디오

브라우저에서 `studio/index.html`을 열면 유형 1과 유형 2를 차례로 사용할 수 있습니다. 입력과 합성은 기기에서 처리합니다.

| 서비스 | 사용 방법 |
| --- | --- |
| 유형 1 · 가사 | 첫 소절로 네 줄짜리 후보 세 개를 만듭니다. 하나를 골라 각 행을 수정하거나 TXT로 저장합니다. 수정 내용은 현재 브라우저에 자동 저장됩니다. |
| 유형 2 · 가창 | 확정한 네 줄을 104 BPM과 96 BPM의 두 선율로 합성합니다. 각각의 보컬 단독과 최종 믹스를 재생하고 선택한 트랙을 WAV로 저장합니다. |

한국어 가창은 줄마다 1~24음절을 지원합니다. 숫자와 영어는 원하는 발음을 한글로 입력합니다. 새로고침하면 저장한 가사에서 다시 렌더링할 수 있습니다.

### 브라우저 엔진

작사 엔진은 입력에 포함된 단어로 18개 장면 중 하나를 선택하고 직접 쓴 구절과 훅을 조합합니다. 범위 밖의 장면에는 범용 구절을 사용합니다. 가창 엔진은 한국어 음절을 분해해 연음·받침을 처리하고, MeloTTS 한국어 모델로 만든 음성 조각을 악보의 음높이와 길이에 맞춰 합성합니다. 두 멜로디에 각각 코드, 베이스, 드럼 반주를 더합니다. [MeloTTS](https://github.com/myshell-ai/MeloTTS)

브라우저 엔진과 보컬 비교 음원을 단일 HTML로 묶으려면 저장소 루트에서 `python studio/build_preview.py studio-preview.html`을 실행합니다.

### 로컬 DiffSinger 옵션

한국어 CHiAKi v1.8.1을 설치한 로컬 Flask 앱에서는 가창 엔진으로 **로컬 CHiAKi**를 선택할 수 있습니다. 공식 배포본의 `Chiaki` 폴더를 `models/Chiaki`에 두거나 `CHIAKI_MODEL_DIR`를 해당 폴더로 설정하고, 같은 Python 환경에 `onnxruntime`을 설치한 뒤 서버를 실행합니다. 기존 브라우저 엔진과 같은 악보·반주로 합성합니다. Vocal: CHiAKi (DiffSinger), Suzukaze Chiaki. [모델과 이용 조건](https://huggingface.co/chiakic/chiaki-diffsinger/tree/v1.8.1)

### Windows에서 실행

Python 3.12 환경에서 저장소 루트의 PowerShell을 사용합니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python backend.py
```

브라우저에서 <http://127.0.0.1:5000>을 엽니다. 설치 후 브라우저 작사와 가창은 로컬에서 실행됩니다.

### 기존 LSTM 모델과 API

서버는 시작할 때 `outputs/lyrics_generation_model.h5`의 Embedding, LSTM, Dense 가중치를 읽습니다. 단어 번호는 기존 토크나이저에서 내보낸 `outputs/vocabulary.json`을 사용합니다. 입력에 사전 밖 단어만 있으면 첫 소절은 보존하고 빈 문맥에서 이어 씁니다.

`POST /generate_lyrics`에 `{"seed_text":"새벽빛이 창가에 내려","service_type":2}`를 보냅니다. 유형을 생략하면 유형 1입니다. 결과의 `generated_lyrics`는 전체 가사이며 유형 2에는 Base64로 인코딩된 PCM WAV인 `audio_wav`가 추가됩니다.

기존 학습 실험은 `main.ipynb`와 `lyrics_generator_script.py`에 있습니다.

### 후렴 샘플

`static/chorus.html`에서 직접 쓴 네 줄 후렴 〈한 정거장 더〉를 들을 수 있습니다. 한국어 음절별 음높이와 길이를 지정해 104 BPM의 8마디 선율에 맞췄습니다. 샘플을 다시 렌더링하려면 가상환경에 `praat-parselmouth==0.4.7`을 설치한 뒤 `python chorus_sample.py`를 실행합니다.
