@echo off
title DS-505 Petrol Pump Fraud Shield
echo Starting Petrol Pump Card Payment Fraud Detection Dashboard...

cd /d "%~dp0"

if not exist "venv\Scripts\activate.bat" (
    echo [1/3] Creating virtual environment...
    python -m venv venv
    echo [2/3] Installing pinned dependencies...
    call venv\Scripts\activate.bat
    pip install -r requirements.txt
) else (
    call venv\Scripts\activate.bat
)

echo [3/3] Launching Streamlit Dashboard in browser...
streamlit run app/app.py
pause
