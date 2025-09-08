@echo off
echo Starting Business Q&A Chatbot...
echo.

echo Starting backend server...
start "Backend" python backend.py

echo Waiting for backend to start...
timeout /t 5

echo Starting frontend server...
start "Frontend" python -m http.server 3000

echo.
echo ======================================
echo Chatbot started successfully!
echo ======================================
echo Backend:  http://localhost:8000
echo Frontend: http://localhost:3000
echo.
echo Make sure Ollama is running: ollama serve
echo ======================================

pause
