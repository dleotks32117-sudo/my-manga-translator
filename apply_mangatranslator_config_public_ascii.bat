@echo off
setlocal EnableExtensions DisableDelayedExpansion

REM MangaTranslator public config installer
REM This file is ASCII-only and has no UTF-8 BOM, so it works in Windows CMD.

set "APP_DIR=%LOCALAPPDATA%\MangaTranslator"
set "DEST=%APP_DIR%\config.json"

if "%~1"=="" (
    set "SRC=%~dp0config.public.json"
) else (
    set "SRC=%~1"
)

echo.
echo [MangaTranslator Config Installer]
echo Source: "%SRC%"
echo Target: "%DEST%"
echo.

if not exist "%SRC%" (
    echo [ERROR] Source config file not found.
    echo Put config.public.json in the same folder as this BAT,
    echo or drag and drop a JSON config file onto this BAT.
    echo.
    pause
    exit /b 1
)

REM Validate JSON using Windows PowerShell.
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Get-Content -Raw -LiteralPath $env:SRC | ConvertFrom-Json | Out-Null; exit 0 } catch { Write-Host '[ERROR] Invalid JSON file.'; Write-Host $_.Exception.Message; exit 1 }"
if errorlevel 1 (
    echo.
    echo [ERROR] JSON validation failed. Config was not changed.
    echo.
    pause
    exit /b 1
)

if not exist "%APP_DIR%" (
    mkdir "%APP_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create target folder.
        echo Target folder: "%APP_DIR%"
        echo.
        pause
        exit /b 1
    )
)

for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"`) do set "TS=%%I"

if exist "%DEST%" (
    set "BACKUP=%APP_DIR%\config.backup.%TS%.json"
    copy /Y "%DEST%" "%BACKUP%" >nul
    if errorlevel 1 (
        echo [ERROR] Failed to create backup.
        echo Backup path: "%BACKUP%"
        echo.
        pause
        exit /b 1
    )
    echo Backup created: "%BACKUP%"
)

copy /Y "%SRC%" "%DEST%" >nul
if errorlevel 1 (
    echo [ERROR] Failed to copy config file.
    echo.
    pause
    exit /b 1
)

echo.
echo [OK] Config applied successfully.
echo Restart MangaTranslator.
echo API keys and HuggingFace token are intentionally blank in this public config.
echo Each user must enter their own keys in the WebUI.
echo.
pause
exit /b 0
