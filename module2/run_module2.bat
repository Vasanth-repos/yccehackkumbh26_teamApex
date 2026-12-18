@echo off
setlocal EnableDelayedExpansion

REM MED-03 Module 2 - Continuation Launcher from Module 1 Outputs
for %%I in ("%~dp0..") do set "REPO_ROOT=%%~fI"
cd /d "%REPO_ROOT%"

set "PYTHON_EXE=%REPO_ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found at "%PYTHON_EXE%".
    pause
    exit /b 1
)

set "M1_INPUT=%~1"
set "CANCER_TYPE=%~2"

if "%M1_INPUT%"=="" (
    echo ============================================================================
    echo   MED-03 MODULE 2 - VARIANT ANNOTATION, STRING NETWORK ^& REACTOME LAUNCHER
    echo ============================================================================
    echo.
    echo Available Module 1 job directories in outputs\module1\:
    set "COUNT=0"
    for /d %%D in ("%REPO_ROOT%\outputs\module1\*") do (
        if exist "%%~fD\module1_result.json" (
            set /a COUNT+=1
            set "DIR_!COUNT!=%%~fD"
            echo   [!COUNT!] %%~nxD
        )
        if exist "%%~fD\run_out\module1_result.json" (
            set /a COUNT+=1
            set "DIR_!COUNT!=%%~fD\run_out"
            echo   [!COUNT!] %%~nxD\run_out
        )
    )
    echo   [0] Enter a custom Module 1 directory or module1_result.json path
    echo.
    set /p "CHOICE=Select a Module 1 output number [default 1]: "
    if "!CHOICE!"=="" set "CHOICE=1"

    if "!CHOICE!"=="0" (
        set /p "M1_INPUT=Enter path to Module 1 output directory or module1_result.json: "
    ) else (
        for %%I in ("!CHOICE!") do set "M1_INPUT=!DIR_%%~I!"
    )

    if "!M1_INPUT!"=="" (
        echo [ERROR] No Module 1 output selected or available. Run module1\run_module1.bat first.
        pause
        exit /b 1
    )

    set /p "CANCER_TYPE=TCGA Cancer Type [e.g., COADREAD, LUAD, BRCA, leave blank for Pan-cancer]: "
    if "!CANCER_TYPE!"=="=" set "CANCER_TYPE="
)

echo.
echo [INFO] Continuing Module 2 from Module 1 output: "%M1_INPUT%"
if "%CANCER_TYPE%"=="" (
    echo [INFO] Cancer Type: Pan-cancer [unspecified]
) else (
    echo [INFO] Cancer Type: %CANCER_TYPE%
)
echo.

set "CT_ARG="
if not "%CANCER_TYPE%"=="" set "CT_ARG=--cancer-type "%CANCER_TYPE%""

if exist "%M1_INPUT%\module1_result.json" (
    "%PYTHON_EXE%" "%REPO_ROOT%\scripts\run_module2.py" --module1-dir "%M1_INPUT%" %CT_ARG%
) else (
    "%PYTHON_EXE%" "%REPO_ROOT%\scripts\run_module2.py" --module1-json "%M1_INPUT%" %CT_ARG%
)

set "EXIT_CODE=%ERRORLEVEL%"
echo.
if "%~1"=="" pause
exit /b %EXIT_CODE%
