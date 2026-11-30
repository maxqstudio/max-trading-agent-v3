@echo off
cd /d "%~dp0"
title Max Trading Agent v2 - SIMULATOR MODE
echo Starting Max Trading Agent v2 in Built-in SIMULATOR Mode...
echo Opening V3 Lite Quant Cockpit at http://127.0.0.1:8766
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8766"
".venv\Scripts\python.exe" -m backend.main --sim
pause
