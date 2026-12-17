@echo off
setlocal
cd /d "%~dp0"
set "studio_python=%~dp0.venv\Scripts\python.exe"
if not exist "%studio_python%" set "studio_python=%~dp0..\..\work\venv\Scripts\python.exe"
if not exist "%studio_python%" (
  echo Install the Python environment as described in README.md.
  pause
  exit /b 1
)
if not defined CHIAKI_MODEL_DIR if exist "%~dp0..\..\work\voice-lab\models\files\acoustic.onnx" set "CHIAKI_MODEL_DIR=%~dp0..\..\work\voice-lab\models"
"%studio_python%" -B -c "import threading, webbrowser; from backend import app; threading.Timer(1, lambda: webbrowser.open('http://127.0.0.1:5000')).start(); app.run(host='127.0.0.1',port=5000)"
if errorlevel 1 pause
