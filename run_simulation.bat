@echo off
echo Uninstalling problematic torchvision...
py -m pip uninstall -y torchvision

echo Installing dependencies...
py -m pip install -r requirements.txt
echo.
echo Please ensure Ollama is running (run 'ollama serve' in another terminal if needed).
echo Pulling Gemma 2 model...
ollama pull gemma2:9b
echo.
echo Starting Mafia Simulation...
py mafia_simulation.py
pause
