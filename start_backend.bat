@echo off
setlocal
cd /d "%~dp0"
"C:\Program Files\Python311\python.exe" -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
