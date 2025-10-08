# Business Q&A Chatbot

A complete, free, and locally-running AI chatbot system for answering questions about your business documents. Built with FastAPI, Ollama, and HuggingFace Transformers.

![Chatbot Interface](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

##  Image

![chatbotscreenshot](https://github.com/user-attachments/assets/16bb988c-344d-4840-b275-06b3769e70b3)

## 🌟 Features

- **100% Free**: No API costs, runs entirely on your machine
- **Privacy-First**: All data stays on your computer
- **Multi-Format Support**: PDF, TXT document processing
- **Smart Search**: Vector-based semantic search with FAISS
- **Source Citations**: Always shows which documents answers come from
- **Modern UI**: Beautiful, responsive web interface
- **Easy Setup**: Automated installation and startup scripts

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   FastAPI       │    │   Ollama        │
│   (HTML/JS)     │◄──►│   Backend       │◄──►│   (Local LLM)   │
│   Port 3000     │    │   Port 8000     │    │   Port 11434    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐
                       │  HuggingFace    │
                       │  Embeddings     │
                       │  + FAISS Store  │
                       └─────────────────┘
```

## 🚀 Quick Start

### Option 1: Automated Setup (Recommended)

```bash
# 1. Clone or create project directory
mkdir chatbot-project
cd chatbot-project

# 2. Copy all files to this directory
# (requirements.txt, backend.py, index.html, setup.py)

# 3. Run automated setup
python setup.py
```

### Option 2: Manual Setup

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or
.venv\Scripts\activate     # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install and setup Ollama
# Visit https://ollama.ai/ and install
ollama serve
ollama pull llama2

# 4. Start the system
python backend.py &
python -m http.server 3000
```

## 📋 Requirements

### System Requirements
- **Python**: 3.8 or higher
- **RAM**: 8GB minimum (16GB recommended)
- **Storage**: 4GB free space for models
- **OS**: Windows 10+, macOS 10.15+, or Linux

### Dependencies
- FastAPI & Uvicorn
- LangChain + Community extensions
- HuggingFace Transformers
- FAISS (CPU version)
- Ollama (separate installation)

## 🔧 Installation Guide

### Step 1: Install Ollama

1. Visit [ollama.ai](https://ollama.ai/)
2. Download and install for your operating system
3. Start Ollama server:
   ```bash
   ollama serve
   ```

### Step 2: Install a Model

```bash
# Recommended models (choose one):
ollama pull llama2        # Best balance (4GB)
ollama pull mistral       # Faster alternative (4GB)
ollama pull llama2:13b    # Higher quality (7GB)
```

### Step 3: Setup Python Environment

```bash
# Create isolated environment
python -m venv .venv

# Activate environment
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### Step 4: Start the System

```bash
# Terminal 1: Backend server
python backend.py

# Terminal 2: Frontend server  
python -m http.server 3000

# Or use the startup scripts:
./start_chatbot.sh    # Linux/Mac
start_chatbot.bat     # Windows
```

### Step 5: Access the Application

Open your browser to: **http://localhost:3000**

## 📖 Usage Guide

### 1. System Status Check
- Green indicators = Ready to use
- Red indicators = Needs attention
- Yellow indicators = Partially ready

### 2. Loading Documents

**Option A: Upload Files**
1. Click the upload area or drag files
2. Select PDF or TXT files
3. Click "Process Documents"
4. Wait for processing to complete

**Option B: Use Sample Data**
1. Click "Load Sample Data"
2. System loads example business documents
3. Ready to ask questions immediately

### 3. Asking Questions

- Type questions in natural language
- Examples:
  - "What is our remote work policy?"
  - "What are the pricing tiers for websites?"
  - "Tell me about employee benefits"
  - "How can customers contact support?"

### 4. Understanding Responses

- AI provides answers based on your documents
- Sources are shown below each response
- Click sources to see relevant document excerpts

## 🛠️ Configuration

### Model Selection
Change the AI model in the sidebar:
- **llama2**: Best overall performance
- **mistral**: Faster responses
- **codellama**: Good for technical documents

### Backend Configuration
Edit `backend.py` for advanced settings:

```python
# Change embedding model
model_name="sentence-transformers/all-MiniLM-L6-v2"

# Adjust chunk size for processing
chunk_size=1000
chunk_overlap=200

# Modify retrieval settings
search_kwargs={"k": 4}  # Number of relevant chunks
```

### Frontend Configuration
Edit `index.html` to change API endpoint:

```javascript
const API_BASE_URL = 'http://localhost:8000/api';
```

## 🔍 API Documentation

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/status` | System status and health |
| POST | `/api/init` | Initialize chatbot with model |
| POST | `/api/upload` | Upload and process documents |
| POST | `/api/chat` | Ask questions |
| POST | `/api/sample-data` | Load sample business data |
| DELETE | `/api/chat` | Clear chat history |

### Example API Usage

```python
import requests

# Check status
response = requests.get('http://localhost:8000/api/status')
print(response.json())

# Ask question
response = requests.post('http://localhost:8000/api/chat', 
    json={'question': 'What is our pricing?'})
print(response.json())
```

## 🐛 Troubleshooting

### Common Issues

**1. "Cannot connect to backend"**
```bash
# Check if backend is running
curl http://localhost:8000/health

# Restart backend
python backend.py
```

**2. "Ollama not running"**
```bash
# Check Ollama status
ollama list

# Restart Ollama
ollama serve
```

**3. "Model not found"**
```bash
# Install model
ollama pull llama2

# Verify installation
ollama list
```

**4. "Memory error" or slow responses**
- Use smaller model: `ollama pull llama2:7b`
- Close other applications
- Increase system RAM

**5. "No response from AI"**
- Check if documents are processed
- Try "Load Sample Data"
- Restart backend server

### Debug Mode

Enable debug logging in `backend.py`:

```python
import logging
logging.basicConfig(level=logging
