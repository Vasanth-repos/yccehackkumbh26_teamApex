@echo off
setlocal EnableDelayedExpansion

REM MED-03 Module 1 - One-Click / Easy CLI Launcher
for %%I in ("%~dp0..") do set "REPO_ROOT=%%~fI"
cd /d "%REPO_ROOT%"

set "PYTHON_EXE=%REPO_ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found at "%PYTHON_EXE%".
    echo Run: python -m venv .venv ^&^& .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

set "INPUT_FILE=%~1"
set "GENOME_BUILD=%~2"
set "ASSAY_TYPE=%~3"
set "SAMPLE_ID=%~4"

if "%INPUT_FILE%"=="" (
    echo ============================================================================
    echo   MED-03 MODULE 1 - SOMATIC MUTATIONAL SIGNATURE RECOVERY LAUNCHER
    echo ============================================================================
    echo.
    echo Available sample files in module1\sample_inputs\ [all GRCh37]:
    set "COUNT=0"
    for %%F in ("%REPO_ROOT%\module1\sample_inputs\*.*") do (
        set /a COUNT+=1
        set "FILE_!COUNT!=%%~fF"
        echo   [!COUNT!] %%~nxF
    )
    echo   [0] Enter a custom .maf / .vcf file path
    echo.
    set /p "CHOICE=Select a sample number [default 1]: "
    if "!CHOICE!"=="" set "CHOICE=1"

    if "!CHOICE!"=="0" (
        set /p "INPUT_FILE=Enter full or relative path to .maf/.vcf file: "
    ) else (
        for %%I in ("!CHOICE!") do set "INPUT_FILE=!FILE_%%~I!"
    )

    if "!INPUT_FILE!"=="" (
        echo [ERROR] Invalid selection.
        pause
        exit /b 1
    )

    set /p "GENOME_BUILD=Genome build [GRCh37 / GRCh38, leave blank to auto-detect]: "
    if "!GENOME_BUILD!"=="=" set "GENOME_BUILD="

    set /p "ASSAY_TYPE=Assay type [WGS / WES / TARGETED, default WGS]: "
    if "!ASSAY_TYPE!"=="" set "ASSAY_TYPE=WGS"

    set /p "SAMPLE_ID=Sample ID [leave blank to auto-detect]: "
    if "!SAMPLE_ID!"=="=" set "SAMPLE_ID="
) else (
    if "%ASSAY_TYPE%"=="" set "ASSAY_TYPE=WGS"
)

echo.
echo [INFO] Running Module 1 on: "%INPUT_FILE%"
if "%GENOME_BUILD%"=="" (
    echo [INFO] Genome Build: auto-detect from file ^| Assay: %ASSAY_TYPE%
) else (
    echo [INFO] Genome Build: %GENOME_BUILD% ^| Assay: %ASSAY_TYPE%
)
echo.

set "BUILD_ARG="
if not "%GENOME_BUILD%"=="" set "BUILD_ARG=--genome-build "%GENOME_BUILD%""

set "SAMPLE_ARG="
if not "%SAMPLE_ID%"=="" set "SAMPLE_ARG=--sample-id "%SAMPLE_ID%""

"%PYTHON_EXE%" "%REPO_ROOT%\scripts\run_module1.py" --input "%INPUT_FILE%" %BUILD_ARG% --assay-type "%ASSAY_TYPE%" %SAMPLE_ARG%

set "EXIT_CODE=%ERRORLEVEL%"
echo.
if "%~1"=="" pause
exit /b %EXIT_CODE%
