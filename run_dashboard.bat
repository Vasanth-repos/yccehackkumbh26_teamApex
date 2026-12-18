@echo off
cd /d "%~dp0"
echo ============================================================================
echo  MED-03 PAN-CANCER GENOMIC INTELLIGENCE WORKSTATION (FastAPI + Interactive UI)
echo ============================================================================
echo  Starting server at http://127.0.0.1:8050 ...
start "" http://127.0.0.1:8050
".\.venv\Scripts\python.exe" -m uvicorn app.server:app --host 127.0.0.1 --port 8050
pause
