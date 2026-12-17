import base64
import os
from pathlib import Path
from importlib.util import find_spec
from flask import Response, Flask, jsonify, redirect, request, send_from_directory
from lyrics_model import LyricsModel

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8192
model = LyricsModel()
model_path = Path(os.environ.get("CHIAKI_MODEL_DIR", app.root_path + "/models/Chiaki"))
neural_enabled = (model_path/"files/acoustic.onnx").is_file() and find_spec("onnxruntime") is not None
neural_singer = None


@app.get("/")
def home():
    return redirect("/studio/index.html")


@app.get("/studio/<path:filename>")
def studio_file(filename):
    if neural_enabled and filename == "index.html":
        html = (Path(app.root_path)/"studio/index.html").read_text("utf-8")
        return html.replace('<fieldset id="engines" hidden>', '<fieldset id="engines">')
    return send_from_directory(app.root_path + "/studio", filename)


@app.post("/api/sing")
def sing_score():
    if not neural_enabled:
        return jsonify(error="로컬 CHiAKi 모델을 먼저 설정해 주세요."), 503
    from neural_vocal import LOCK, NeuralSinger, validate_score
    try:
        rows, beat = validate_score(request.get_json(silent=True))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    global neural_singer
    with LOCK:
        if neural_singer is None:
            neural_singer = NeuralSinger(model_path)
        return Response(neural_singer.render(rows, beat), mimetype="application/octet-stream")


@app.post("/generate_lyrics")
def generate_lyrics():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="JSON 요청이 필요해요."), 400
    seed = body.get("seed_text")
    mode = body.get("service_type", 1)
    if not isinstance(seed, str) or not 1 <= len(seed.strip()) <= 240:
        return jsonify(error="첫 소절은 1~240자로 입력해 주세요."), 400
    if type(mode) is not int or mode not in (1, 2):
        return jsonify(error="서비스 유형을 선택해 주세요."), 400
    lyrics = model.generate(seed.strip())
    result = dict(generated_lyrics=lyrics, service_type=mode)
    if mode == 2:
        from audio_demo import render_demo
        result["audio_wav"] = base64.b64encode(render_demo(lyrics)).decode("ascii")
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
