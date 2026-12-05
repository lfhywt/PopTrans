@echo off
setlocal
set "PROJECT=%~dp0"
set "PYTHON=%PROJECT%.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Missing Python environment: "%PYTHON%"
    exit /b 1
)

"%PYTHON%" -B -X utf8 "%PROJECT%scripts\build_local.py" --clean
exit /b %ERRORLEVEL%
