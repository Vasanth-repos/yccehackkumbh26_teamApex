@echo off
setlocal
for %%I in ("%~dp0..") do set "REPO_ROOT=%%~fI"
cd /d "%REPO_ROOT%"

set "PYTHON_EXE=%REPO_ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found at "%PYTHON_EXE%".
    pause
    exit /b 1
)

echo [INFO] Running MED-03 Module 1 Benchmarks A and B...
"%PYTHON_EXE%" "%REPO_ROOT%\scripts\benchmark_module1.py"
set "EXIT_CODE=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %EXIT_CODE%
