@echo off
cd /d "%~dp0"
echo Starting Context-Based Automated Paper Checking System...
".venv\Scripts\python.exe" -m streamlit run app.py
pause
