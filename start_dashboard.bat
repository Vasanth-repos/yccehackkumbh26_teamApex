@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
set "URL=http://127.0.0.1:8050"

echo ============================================================================
echo   MED-03 PAN-CANCER GENOMIC INTELLIGENCE WORKSTATION
echo ============================================================================
echo.

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Python virtual environment not found at:
    echo         "%PYTHON_EXE%"
    echo         Create it with: python -m venv .venv ^&^& .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

REM Check if port 8050 is already serving
powershell -NoProfile -Command "try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 8050); $c.Close(); exit 0 } catch { exit 1 }" >nul 2>&1
if %ERRORLEVEL%==0 (
    echo [OK] Dashboard server is already running at %URL%
    echo [INFO] Opening browser...
    start "" "%URL%"
    echo.
    echo Close this window anytime; the existing background server will keep running.
    timeout /t 4 >nul
    exit /b 0
)

echo [INFO] Starting FastAPI + Interactive Oncology Workbench on %URL% ...
echo [INFO] Waiting for server readiness before opening browser...

REM Wait in background until port 8050 responds, then open browser automatically
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 45; $i++) { try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 8050); $c.Close(); Start-Process '%URL%'; break } catch { Start-Sleep -Milliseconds 500 } }"

"%PYTHON_EXE%" -m uvicorn app.server:app --host 127.0.0.1 --port 8050

if errorlevel 1 (
    echo.
    echo [ERROR] Dashboard server exited with error code %ERRORLEVEL%.
    pause
)
endlocal
