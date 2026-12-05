@echo off
setlocal
set "PROJECT=%~dp0"
set "TOOLS=%PROJECT%.build-tools"
set "PYTHON=%PROJECT%.venv\Scripts"

if not exist "%TOOLS%\go\bin\go.exe" (
    echo Missing Go: "%TOOLS%\go\bin\go.exe"
    exit /b 1
)
if not exist "%TOOLS%\node\npm.cmd" (
    echo Missing npm: "%TOOLS%\node\npm.cmd"
    exit /b 1
)
if not exist "%PYTHON%\python.exe" (
    echo Missing Python environment: "%PYTHON%\python.exe"
    exit /b 1
)

set "PATH=%TOOLS%\go\bin;%TOOLS%\node;%PYTHON%;%PATH%"
set "GOPROXY=https://goproxy.cn|https://mirrors.aliyun.com/goproxy"
set "PYTHONUTF8=1"

"%PYTHON%\python.exe" "%PROJECT%scripts\build_local.py"
exit /b %ERRORLEVEL%
