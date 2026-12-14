
@echo off
cd /d "%~dp0"

echo ==============================
echo Installing requirements...
echo ==============================

py -m pip install -r requirements.txt
if errorlevel 1 goto error

echo.
echo ==============================
echo Building SpeechEnhancer.exe...
echo ==============================

py -m PyInstaller --noconfirm --clean --onefile --console --hidden-import gui --hidden-import make_samples --name SpeechEnhancer --distpath "dist\SpeechEnhancer" main.py

if errorlevel 1 goto error

echo.
echo ==============================
echo Copying project files...
echo ==============================

if exist samples xcopy /E /I /Y samples "dist\SpeechEnhancer\samples"
if exist run_demo.bat copy /Y run_demo.bat "dist\SpeechEnhancer\"
if exist README.md copy /Y README.md "dist\SpeechEnhancer\"

if not exist "dist\SpeechEnhancer\SpeechEnhancer.exe" goto error

echo.
echo BUILD SUCCESSFUL!
echo Starting application...

start "" "%~dp0dist\SpeechEnhancer\SpeechEnhancer.exe"

pause
exit /b 0

:error
echo.
echo BUILD FAILED! Check the error messages above.
pause
exit /b 1
