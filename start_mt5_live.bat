@echo off
cd /d "%~dp0"
title Max Trading Agent V3 Lite - MT5 PAPER BRIDGE
echo Starting Max Trading Agent V3 Lite in paper-first MT5 bridge mode...
echo If runtime acceptance requires MT5 sync, attach 'MaxTradingBridgeLiteV3' on XAUUSD M1.
".venv\Scripts\python.exe" scripts\mt5_ea.py
echo Opening V3 Lite Quant Cockpit at http://127.0.0.1:8766
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8766"
".venv\Scripts\python.exe" -m backend.main
pause
