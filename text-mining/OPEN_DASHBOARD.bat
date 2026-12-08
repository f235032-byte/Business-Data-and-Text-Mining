@echo off
setlocal
cd /d "%~dp0"
set "ENV=%LOCALAPPDATA%\TextMiningDashboard\venv312"
if not exist "%ENV%\Scripts\python.exe" (
 py -3.12 -m venv "%ENV%"
 if errorlevel 1 goto fail
)
"%ENV%\Scripts\python.exe" -c "import PyQt5.QtWidgets, pandas, sklearn, numpy, nltk, matplotlib, joblib" >nul 2>&1
if errorlevel 1 (
 "%ENV%\Scripts\python.exe" -m pip install -r requirements.txt
 if errorlevel 1 goto fail
)
"%ENV%\Scripts\python.exe" -m app.main
if errorlevel 1 goto fail
exit /b 0
:fail
echo Dashboard could not start. Install Python 3.12 (64-bit) and check internet for first setup.
pause
exit /b 1
