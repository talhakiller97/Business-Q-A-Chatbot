#!/usr/bin/env python3
"""
Business Q&A Chatbot Setup Script
==================================
Automated setup for the complete chatbot system with Ollama integration.
"""

import os
import sys
import subprocess
import requests
import time
from pathlib import Path


def print_step(step, message):
    """Print formatted step message."""
    print(f"\n{'=' * 60}")
    print(f"STEP {step}: {message}")
    print(f"{'=' * 60}")


def run_command(command, description="", check=True):
    """Run a system command with error handling."""
    print(f"Running: {command}")
    try:
        result = subprocess.run(command, shell=True, check=check,
                                capture_output=True, text=True)
        if result.stdout:
            print(result.stdout)
        return result
    except subprocess.CalledProcessError as e:
        print(f"Error: {e}")
        if e.stderr:
            print(f"Error output: {e.stderr}")
        if check:
            sys.exit(1)
        return None


def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("Error: Python 3.8 or higher is required")
        sys.exit(1)
    print(f"✓ Python {version.major}.{version.minor}.{version.micro} detected")


def create_project_structure():
    """Create the project directory structure."""
    directories = [
        "documents",  # For uploaded documents
        "logs",  # For application logs
        "data"  # For vector store data
    ]

    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✓ Created directory: {directory}")


def install_python_dependencies():
    """Install Python dependencies."""
    print("Installing Python dependencies...")

    # Check if we're in a virtual environment
    in_venv = hasattr(sys, 'real_prefix') or (
            hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix
    )

    if not in_venv:
        print("Warning: Not in a virtual environment. Consider creating one:")
        print("python -m venv .venv")
        print("source .venv/bin/activate  # Linux/Mac")
        print(".venv\\Scripts\\activate     # Windows")
        response = input("Continue anyway? (y/N): ")
        if response.lower() != 'y':
            sys.exit(1)

    run_command("pip install --upgrade pip")
    run_command("pip install -r requirements.txt")
    print("✓ Python dependencies installed")


def check_ollama_installation():
    """Check if Ollama is installed and running."""
    print("Checking Ollama installation...")

    # Check if ollama command exists
    result = run_command("ollama --version", check=False)
    if result is None or result.returncode != 0:
        print("❌ Ollama not found!")
        print("\nPlease install Ollama:")
        print("1. Visit: https://ollama.ai/")
        print("2. Download and install for your OS")
        print("3. Run: ollama serve")
        print("4. Run: ollama pull llama2")
        return False

    print("✓ Ollama command found")

    # Check if Ollama server is running
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            print(f"✓ Ollama server running with {len(models)} models")

            if models:
                print("Available models:")
                for model in models:
                    print(f"  - {model['name']}")
            else:
                print("⚠️  No models installed. Run: ollama pull llama2")

            return True
        else:
            print("❌ Ollama server not responding")
            return False

    except requests.exceptions.ConnectionError:
        print("❌ Ollama server not running")
        print("Start it with: ollama serve")
        return False
    except Exception as e:
        print(f"❌ Error checking Ollama: {e}")
        return False


def install_ollama_model():
    """Install a recommended Ollama model."""
    print("Installing recommended Ollama model...")

    recommended_models = [
        ("llama2", "Good balance of performance and resource usage"),
        ("mistral", "Fast and efficient alternative"),
        ("llama2:7b", "Specific 7B parameter version")
    ]

    print("Recommended models:")
    for i, (model, desc) in enumerate(recommended_models, 1):
        print(f"{i}. {model} - {desc}")

    choice = input(f"Choose model (1-{len(recommended_models)}) or press Enter for llama2: ")

    if not choice:
        model_name = "llama2"
    else:
        try:
            model_name = recommended_models[int(choice) - 1][0]
        except (ValueError, IndexError):
            print("Invalid choice, using llama2")
            model_name = "llama2"

    print(f"Installing {model_name}... (this may take several minutes)")
    result = run_command(f"ollama pull {model_name}", check=False)

    if result and result.returncode == 0:
        print(f"✓ Model {model_name} installed successfully")
        return True
    else:
        print(f"❌ Failed to install model {model_name}")
        return False


def create_startup_scripts():
    """Create startup scripts for easy launching."""

    # Windows batch file
    with open("start_chatbot.bat", "w") as f:
        f.write("""@echo off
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
""")

    # Linux/Mac shell script
    with open("start_chatbot.sh", "w") as f:
        f.write("""#!/bin/bash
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
""")

    # Make shell script executable
    os.chmod("start_chatbot.sh", 0o755)

    print("✓ Startup scripts created:")
    print("  - start_chatbot.bat (Windows)")
    print("  - start_chatbot.sh (Linux/Mac)")


def test_system():
    """Test the complete system."""
    print("Testing system components...")

    # Test backend
    print("Starting backend server for testing...")
    backend_process = subprocess.Popen([sys.executable, "backend.py"])

    # Wait for backend to start
    time.sleep(5)

    try:
        # Test backend health
        response = requests.get("http://localhost:8000/health", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print(f"✓ Backend health check passed: {data['status']}")
        else:
            print("❌ Backend health check failed")

        # Test status endpoint
        response = requests.get("http://localhost:8000/api/status", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print(f"✓ Status endpoint working")
            print(f"  Ollama: {'✓' if data['ollama_status'] else '❌'}")
            print(f"  Models: {len(data['available_models'])}")
        else:
            print("❌ Status endpoint failed")

    except Exception as e:
        print(f"❌ Backend test failed: {e}")
    finally:
        backend_process.terminate()
        backend_process.wait()

    print("✓ System test completed")


def main():
    """Main setup function."""
    print("Business Q&A Chatbot Setup")
    print("=" * 40)

    try:
        # Step 1: Check Python version
        print_step(1, "Checking Python Version")
        check_python_version()

        # Step 2: Create project structure
        print_step(2, "Creating Project Structure")
        create_project_structure()

        # Step 3: Install Python dependencies
        print_step(3, "Installing Python Dependencies")
        install_python_dependencies()

        # Step 4: Check Ollama
        print_step(4, "Checking Ollama Installation")
        ollama_ok = check_ollama_installation()

        # Step 5: Install Ollama model if needed
        if ollama_ok:
            print_step(5, "Checking Ollama Models")
            try:
                response = requests.get("http://localhost:11434/api/tags", timeout=5)
                models = response.json().get("models", [])
                if not models:
                    install_ollama_model()
                else:
                    print("✓ Models already installed")
            except:
                print("⚠️  Could not check models - make sure Ollama is running")

        # Step 6: Create startup scripts
        print_step(6, "Creating Startup Scripts")
        create_startup_scripts()

        # Step 7: Test system
        if ollama_ok:
            print_step(7, "Testing System")
            test_system()

        # Final instructions
        print_step("✓", "Setup Complete!")
        print("""
Your Business Q&A Chatbot is now set up!

To start the system:

1. Make sure Ollama is running:
   ollama serve

2. Start the chatbot:
   Windows: double-click start_chatbot.bat
   Linux/Mac: ./start_chatbot.sh

   Or manually:
   - Terminal 1: python backend.py
   - Terminal 2: python -m http.server 3000
   - Browser: http://localhost:3000

Features:
- Upload PDF and TXT documents
- Ask questions about your documents
- Uses local AI (no API costs)
- Includes sample business data for testing

Troubleshooting:
- Check logs/ directory for error logs
- Ensure Ollama is running and models are installed
- Check firewall settings if connection fails

Enjoy your new AI chatbot!
        """)

    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nSetup failed with error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()