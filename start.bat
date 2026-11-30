@echo off
title FocalNetFuse Multimodal Image Fusion Dashboard
echo ======================================================================
echo          FocalNetFuse: Multimodal Image Fusion System
echo                 Mini Project USN: 3BR24AI056
echo ======================================================================
echo.
echo [1/2] Verifying Python Virtual Environment...
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found in .venv.
    echo Please run: py -m venv .venv and install requirements.
    pause
    exit /b 1
)

echo [2/2] Launching Web Dashboard on http://localhost:8000 ...
start http://localhost:8000
.\.venv\Scripts\python.exe app.py --port 8000
pause
