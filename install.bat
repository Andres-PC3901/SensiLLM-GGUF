@echo off
cd /d "%~dp0"
echo Creating the environment (about 3 GB of downloads the first time)...
py -3.13 -m venv .venv || python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
call build_llama.bat
echo.
echo Done. Put your .txt files in texts\ and run SensiLLM-GGUF.bat --model Qwen/Qwen2.5-0.5B --evaluate
pause
