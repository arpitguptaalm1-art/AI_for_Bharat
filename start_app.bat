@echo off
title AI for Bharat - Unified Voice Agent and Scheme Analyziser
cd /d "%~dp0"
echo Starting AI for Bharat unified server at http://127.0.0.1:8000 ...
echo.
echo   Unified Home UI:      http://127.0.0.1:8000
echo   Voice Agent UI:       http://127.0.0.1:8000/demo
echo   Scheme Analyziser UI: http://127.0.0.1:8000/schemes
echo   API Docs (Swagger):   http://127.0.0.1:8000/docs
echo.
echo Press Ctrl+C to stop the server.
echo.
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
pause
