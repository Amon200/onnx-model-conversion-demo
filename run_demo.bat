@echo off
echo ============================================================
echo   ONNX Interoperability Demo - Quick Run
echo   TensorFlow.js (JS) ^<-^> ONNX ^<-^> PyTorch (Python)
echo ============================================================
echo.

REM Activate venv if it exists in this directory
if exist "onnx_env\Scripts\activate.bat" (
    call onnx_env\Scripts\activate.bat
    echo   Using virtual environment: onnx_env
) else (
    echo   No venv found, using system Python
)
echo.

python run_demo.py
echo.
pause
