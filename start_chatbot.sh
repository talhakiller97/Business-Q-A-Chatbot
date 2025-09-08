#!/bin/bash
echo "Starting Business Q&A Chatbot..."
echo

echo "Starting backend server..."
python backend.py &
BACKEND_PID=$!

echo "Waiting for backend to start..."
sleep 5

echo "Starting frontend server..."
python -m http.server 3000 &
FRONTEND_PID=$!

echo
echo "======================================"
echo "Chatbot started successfully!"
echo "======================================"
echo "Backend:  http://localhost:8000"
echo "Frontend: http://localhost:3000"
echo
echo "Make sure Ollama is running: ollama serve"
echo "======================================"
echo
echo "Press Ctrl+C to stop all servers"

# Wait for Ctrl+C
trap 'kill $BACKEND_PID $FRONTEND_PID; exit' SIGINT
wait
