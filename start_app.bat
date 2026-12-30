@echo off
title AI for Bharat — Unified Voice Agent & Scheme Analyziser
cd /d "%~dp0"
echo Starting AI for Bharat unified server at http://127.0.0.1:8000 ...
echo.
echo   Voice Agent UI:       http://127.0.0.1:8000/demo
echo   Scheme Analyziser UI: http://127.0.0.1:8000/schemes
echo   API Docs (Swagger):   http://127.0.0.1:8000/docs
echo.
echo Press Ctrl+C to stop the server.
echo.
if exist ".venv\Scripts\uvicorn.exe" (
    ".venv\Scripts\uvicorn.exe" app.main:app --host 127.0.0.1 --port 8000 --reload
) else (
    uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
)
pause
