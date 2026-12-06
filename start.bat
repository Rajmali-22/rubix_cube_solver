@echo off
setlocal
title Rubik's Cube Solver - localhost
cd /d "%~dp0"

rem ---- Find a Python that already has the backend's packages
set "PY="
call :try ".venv\Scripts\python.exe"
if not defined PY call :try "venv\Scripts\python.exe"
if not defined PY call :try python
if not defined PY call :try py -3
if not defined PY call :try "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY call :try "%USERPROFILE%\anaconda3\python.exe"
if not defined PY call :try "%USERPROFILE%\miniconda3\python.exe"
if defined PY goto run

rem ---- None found: install the packages once (needs internet)
echo The backend's Python packages were not found - installing them once...
set "PYI="
python --version >nul 2>&1 && set "PYI=python"
if not defined PYI py -3 --version >nul 2>&1 && set "PYI=py -3"
if not defined PYI goto nopython
%PYI% -m pip install -r backend\requirements.txt
if errorlevel 1 goto installfail
set "PY=%PYI%"

:run
echo Using Python: %PY%
set "OPEN_BROWSER=1"
%PY% backend\main.py
echo.
echo Server stopped.
pause
exit /b 0

:nopython
echo Python 3 was not found. Install it from python.org, then run start.bat again.
pause
exit /b 1

:installfail
echo.
echo Package install failed. Connect to the internet and run start.bat again.
pause
exit /b 1

:try
%* -c "import fastapi, uvicorn, cv2, numpy, PIL, kociemba" >nul 2>&1 && set "PY=%*"
exit /b 0
