@echo off
setlocal
pushd "%~dp0" || exit /b 1

if not exist "model\detector.onnx" (
    echo Missing model\detector.onnx.
    goto failed
)

set "PARKING_PY=.venv\Scripts\python.exe"
if not exist "%PARKING_PY%" (
    py -3.12 -m venv .venv 2>nul
    if errorlevel 1 (
        python -m venv .venv
        if errorlevel 1 goto failed
    )
)

"%PARKING_PY%" -c "import flask, cv2, numpy, onnxruntime" >nul 2>&1
if errorlevel 1 (
    "%PARKING_PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)

echo Open http://127.0.0.1:5000/ in your browser.
"%PARKING_PY%" app.py
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo Startup failed. Make sure Python 3.12 is installed.
pause
popd
exit /b 1
