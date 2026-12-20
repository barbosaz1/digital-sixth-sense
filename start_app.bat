@echo off
rem Sixth Sense CCTV app on Windows (not tested on Windows yet). Needs ffmpeg in PATH and the .venv.
cd /d "%~dp0"
where ffmpeg >nul 2>nul || (echo ffmpeg is missing: install it and add it to PATH & pause & exit /b 1)
if not exist data\app\model\cctv_bundle.pt (
  echo The model bundle is missing: building it from the cycle-10 checkpoints...
  .venv\Scripts\python.exe scripts\build_app_model.py
)
.venv\Scripts\python.exe -m dss.app --open %*
