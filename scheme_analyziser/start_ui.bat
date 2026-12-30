@echo off
title Scheme Analyziser - Web UI
cd /d "%~dp0"
echo Starting Scheme Analyziser Web UI at http://127.0.0.1:8050 ...
echo Press Ctrl+C to stop the server.
echo.
if exist "..\.venv\Scripts\uvicorn.exe" (
    "..\.venv\Scripts\uvicorn.exe" app.main:app --host 127.0.0.1 --port 8050
) else if exist ".venv\Scripts\uvicorn.exe" (
    ".venv\Scripts\uvicorn.exe" app.main:app --host 127.0.0.1 --port 8050
) else (
    uvicorn app.main:app --host 127.0.0.1 --port 8050
)
pause
