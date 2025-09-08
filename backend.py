"""
FastAPI Backend for Business Q&A Chatbot
=========================================
A complete backend with Ollama integration and document processing.
"""

import os
import tempfile
import logging
from typing import List, Optional, Dict, Any
import json

import requests
from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.memory import ConversationBufferMemory
from langchain.schema import Document
from langchain.llms.base import LLM
from langchain.callbacks.manager import CallbackManagerForLLMRun
from langchain.prompts import PromptTemplate

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Business Q&A Chatbot API",
    description="AI-powered document Q&A with Ollama and HuggingFace",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
chatbot_engine = None


# Pydantic models
class QuestionRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, str]] = []


class StatusResponse(BaseModel):
    ollama_status: bool
    available_models: List[str]
    documents_processed: bool
    message: str


class InitRequest(BaseModel):
    model_name: str = "llama2"


class OllamaLLM(LLM):
    """Custom Ollama LLM wrapper for LangChain with robust error handling."""

    model: str = "llama2"
    base_url: str = "http://localhost:11434"

    def __init__(self, model: str = "llama2", **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.base_url = self._find_working_ollama_url()
        logger.info(f"Initialized OllamaLLM with model: {model}, URL: {self.base_url}")

    def _find_working_ollama_url(self) -> str:
        """Find a working Ollama URL."""
        possible_urls = [
            "http://localhost:11434",
            "http://127.0.0.1:11434"
        ]

        for url in possible_urls:
            try:
                response = requests.get(f"{url}/api/tags", timeout=3)
                if response.status_code == 200:
                    logger.info(f"Found working Ollama at: {url}")
                    return url
            except requests.exceptions.RequestException as e:
                logger.debug(f"Failed to connect to {url}: {e}")
                continue

        logger.warning("No working Ollama URL found, using default")
        return "http://localhost:11434"

    @property
    def _llm_type(self) -> str:
        return "ollama"

    def _call(
            self,
            prompt: str,
            stop: Optional[List[str]] = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
    ) -> str:
        """Call Ollama API with comprehensive error handling."""
        try:
            if not prompt.strip():
                return "Please provide a question about your documents."

            payload = {
                "model": self.model,
                "prompt": prompt.strip(),
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "num_ctx": 2048,
                    "num_predict": 512
                }
            }

            logger.info(f"Calling Ollama with model: {self.model}")
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
                generated_text = result.get("response", "").strip()

                if not generated_text:
                    return "I couldn't generate a response. Please try rephrasing your question."

                logger.info("Successfully generated response from Ollama")
                return generated_text

            elif response.status_code == 404:
                available_models = self._get_available_models()
                error_msg = f"Model '{self.model}' not found. Available models: {available_models}"
                logger.error(error_msg)
                return f"Error: {error_msg}. Please run 'ollama pull {self.model}' first."

            else:
                error_msg = f"Ollama API error {response.status_code}"
                logger.error(error_msg)
                return f"Error: {error_msg}. Please check if Ollama is running properly."

        except requests.exceptions.ConnectionError:
            error_msg = "Cannot connect to Ollama. Please ensure Ollama is running."
            logger.error(error_msg)
            return f"Error: {error_msg}"

        except requests.exceptions.Timeout:
            error_msg = "Request timed out. Try using a smaller model."
            logger.error(error_msg)
            return f"Error: {error_msg}"

        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            logger.error(error_msg)
            return f"Error: {error_msg}"

    def _get_available_models(self) -> List[str]:
        """Get list of available models from Ollama."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                return [model["name"] for model in models]
        except Exception as e:
            logger.error(f"Failed to get available models: {e}")
        return []


class DocumentProcessor:
    """Handle document loading and processing."""

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        logger.info("DocumentProcessor initialized")

    def load_document(self, file_path: str, file_type: str) -> List[Document]:
        """Load document based on file type."""
        try:
            logger.info(f"Loading {file_type} file: {file_path}")

            if file_type.lower() == "pdf":
                loader = PyPDFLoader(file_path)
            elif file_type.lower() == "txt":
                loader = TextLoader(file_path, encoding='utf-8')
            else:
                raise ValueError(f"Unsupported file type: {file_type}")

            documents = loader.load()
            logger.info(f"Successfully loaded {len(documents)} document chunks")
            return documents

        except Exception as e:
            logger.error(f"Error loading {file_type} file: {str(e)}")
            raise HTTPException(
                status_code=400,
                detail=f"Error loading {file_type} file: {str(e)}"
            )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into smaller chunks."""
        split_docs = self.text_splitter.split_documents(documents)
        logger.info(f"Split documents into {len(split_docs)} chunks")
        return split_docs


class VectorStoreManager:
    """Manage FAISS vector store operations."""

    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.vectorstore = None
        logger.info("VectorStoreManager initialized")

    def create_vectorstore(self, documents: List[Document]) -> FAISS:
        """Create FAISS vectorstore from documents."""
        if not documents:
            raise ValueError("No documents provided for vectorstore creation")

        logger.info(f"Creating vectorstore from {len(documents)} documents")
        self.vectorstore = FAISS.from_documents(documents, self.embeddings)
        logger.info("Vectorstore created successfully")
        return self.vectorstore

    def add_documents(self, documents: List[Document]):
        """Add new documents to existing vectorstore."""
        if self.vectorstore is None:
            self.vectorstore = self.create_vectorstore(documents)
        else:
            logger.info(f"Adding {len(documents)} documents to existing vectorstore")
            self.vectorstore.add_documents(documents)

    def get_retriever(self, k: int = 4):
        """Get retriever for the vectorstore."""
        if self.vectorstore is None:
            return None
        return self.vectorstore.as_retriever(search_kwargs={"k": k})


class ChatbotEngine:
    """Main chatbot engine integrating all components."""

    def __init__(self, model_name: str = "llama2"):
        logger.info(f"Initializing ChatbotEngine with model: {model_name}")

        # Initialize embeddings (HuggingFace)
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        logger.info("HuggingFace embeddings initialized")

        # Initialize LLM (Ollama)
        self.llm = OllamaLLM(model=model_name)

        # Initialize other components
        self.vector_manager = VectorStoreManager(self.embeddings)
        self.doc_processor = DocumentProcessor()
        self.qa_chain = None
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

        logger.info("ChatbotEngine initialized successfully")

    def process_documents(self, uploaded_files: List[UploadFile]) -> bool:
        """Process uploaded files and create vectorstore."""
        all_documents = []

        for uploaded_file in uploaded_files:
            try:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False,
                                                 suffix=f".{uploaded_file.filename.split('.')[-1]}") as tmp_file:
                    content = uploaded_file.file.read()
                    tmp_file.write(content)
                    tmp_file_path = tmp_file.name

                # Determine file type
                file_extension = uploaded_file.filename.split('.')[-1].lower()

                # Load and process document
                documents = self.doc_processor.load_document(tmp_file_path, file_extension)

                if documents:
                    # Add source metadata
                    for doc in documents:
                        doc.metadata["source"] = uploaded_file.filename

                    # Split documents
                    split_docs = self.doc_processor.split_documents(documents)
                    all_documents.extend(split_docs)

                # Clean up temporary file
                os.unlink(tmp_file_path)

            except Exception as e:
                logger.error(f"Error processing file {uploaded_file.filename}: {e}")
                continue

        if all_documents:
            try:
                # Create or update vectorstore
                if self.vector_manager.vectorstore is None:
                    self.vector_manager.create_vectorstore(all_documents)
                else:
                    self.vector_manager.add_documents(all_documents)

                # Create QA chain
                self._create_qa_chain()
                logger.info(f"Successfully processed {len(uploaded_files)} files")
                return True

            except Exception as e:
                logger.error(f"Error creating vectorstore: {e}")
                raise HTTPException(
                    status_code=500,
                    detail=f"Error creating vectorstore: {str(e)}"
                )

        return False

    def _create_qa_chain(self):
        """Create RetrievalQA chain with custom prompt."""
        retriever = self.vector_manager.get_retriever()
        if retriever:
            # Custom prompt template
            prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer based on the provided context, just say "I couldn't find that information in the documents provided."

Context: {context}

Question: {question}

Helpful Answer:"""

            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )

            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": PROMPT}
            )
            logger.info("QA chain created successfully")

    def get_answer(self, question: str) -> tuple:
        """Get answer for user question."""
        if self.qa_chain is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload documents first before asking questions"
            )

        try:
            logger.info(f"Processing question: {question[:100]}...")
            result = self.qa_chain({"query": question})
            answer = result["result"]
            source_docs = result["source_documents"]

            # Add to memory
            self.memory.chat_memory.add_user_message(question)
            self.memory.chat_memory.add_ai_message(answer)

            logger.info("Successfully generated answer")
            return answer, source_docs

        except Exception as e:
            logger.error(f"Error processing question: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Error processing question: {str(e)}"
            )


# Helper functions
def check_ollama_status() -> tuple:
    """Check if Ollama is running and get available models."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            model_names = [model["name"] for model in models]
            return True, model_names
        else:
            return False, []
    except Exception as e:
        logger.error(f"Ollama status check failed: {e}")
        return False, []


def create_sample_documents() -> List[Document]:
    """Create sample business documents for testing."""
    return [
        Document(
            page_content="""
TechFlow Solutions - Remote Work Policy

Our company supports flexible work arrangements to promote work-life balance and productivity. 
Employees may work remotely up to 4 days per week, with at least 1 day required in the office.

Remote Work Requirements:
1. Maintain availability during core hours (10 AM - 3 PM PST)
2. Use company VPN for all system access
3. Participate in weekly team video conferences
4. Submit daily status updates via Slack

Equipment & Reimbursements:
- Company provides laptop and software licenses
- Internet stipend: $75/month for remote workers
- Home office setup allowance: $500 annually

All remote work arrangements must be approved by your direct supervisor and documented with HR.
            """,
            metadata={"source": "remote_work_policy.pdf"}
        ),
        Document(
            page_content="""
TechFlow Solutions - Customer Support FAQ

Business Hours: Monday-Friday 9 AM - 6 PM PST, Saturday 10 AM - 2 PM PST

Contact Information:
- Support Email: support@techflow.com
- Sales Email: sales@techflow.com  
- Phone: (555) 123-TECH
- Emergency Support: emergency@techflow.com

Services & Pricing:
- Basic Website Package: $5,000 (5 pages, mobile responsive, 1-month support)
- Professional Website: $12,000 (10 pages, CMS, e-commerce integration, 3-month support)
- Mobile App Development: $15,000 - $100,000 (depending on complexity and features)
- Cloud Infrastructure Setup: $2,000 - $10,000
- SEO Optimization: $1,500/month

Project Timelines:
- Simple websites: 4-6 weeks
- Complex websites with e-commerce: 8-12 weeks
- Mobile applications: 4-8 months

We offer a 30-day money-back guarantee on all completed projects.
            """,
            metadata={"source": "customer_support_faq.txt"}
        ),
        Document(
            page_content="""
TechFlow Solutions - Employee Benefits Package

Vacation and Time Off:
- 0-2 years experience: 15 days annually
- 3-5 years experience: 20 days annually  
- 6+ years experience: 25 days annually
- 10 sick days per year (unused days roll over)
- 12 company holidays plus 2 floating holidays

Professional Development:
- Annual learning budget: $2,000 per employee
- Supported certifications: AWS, Google Cloud, Azure, Scrum Master, PMP
- Conference attendance encouraged with company funding
- Internal tech talks and knowledge sharing sessions
- Mentorship programs for career advancement

Health and Wellness Benefits:
- Medical, dental, and vision insurance (company pays 80% of premiums)
- $500 annual wellness stipend for gym, fitness classes, or wellness apps
- Mental health counseling covered through EAP
- Flexible spending account (FSA) available
- On-site fitness center and healthy snacks

Retirement and Financial:
- 401(k) retirement plan with 4% company matching
- 2-year vesting period for employer contributions
- Financial planning resources and workshops
- Stock option program for senior employees
            """,
            metadata={"source": "employee_benefits.pdf"}
        )
    ]


# API Endpoints
@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Business Q&A Chatbot API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "status": "/api/status",
            "initialize": "/api/init",
            "upload": "/api/upload",
            "chat": "/api/chat",
            "sample_data": "/api/sample-data",
            "clear_chat": "/api/chat (DELETE)"
        }
    }


@app.get("/api/status", response_model=StatusResponse)
async def get_system_status():
    """Get comprehensive system status."""
    logger.info("Checking system status")

    # Check Ollama status
    ollama_running, available_models = check_ollama_status()

    # Check if documents are processed
    documents_processed = (
            chatbot_engine is not None and
            chatbot_engine.qa_chain is not None
    )

    status_msg = "System status retrieved successfully"
    if not ollama_running:
        status_msg = "Ollama is not running. Please start Ollama with 'ollama serve'"
    elif not available_models:
        status_msg = "No Ollama models found. Please install a model with 'ollama pull llama2'"

    return StatusResponse(
        ollama_status=ollama_running,
        available_models=available_models,
        documents_processed=documents_processed,
        message=status_msg
    )


@app.post("/api/init")
async def initialize_chatbot(request: InitRequest):
    """Initialize chatbot with specified model."""
    global chatbot_engine

    try:
        logger.info(f"Initializing chatbot with model: {request.model_name}")

        # Check if model is available
        ollama_running, available_models = check_ollama_status()
        if not ollama_running:
            raise HTTPException(
                status_code=503,
                detail="Ollama is not running. Please start Ollama first."
            )

        if request.model_name not in available_models:
            raise HTTPException(
                status_code=400,
                detail=f"Model '{request.model_name}' not available. Available models: {available_models}"
            )

        chatbot_engine = ChatbotEngine(request.model_name)

        return {
            "status": "success",
            "message": f"Chatbot initialized successfully with {request.model_name}",
            "model": request.model_name
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chatbot initialization failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to initialize chatbot: {str(e)}"
        )


@app.post("/api/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """Upload and process documents."""
    global chatbot_engine

    if not chatbot_engine:
        raise HTTPException(
            status_code=400,
            detail="Chatbot not initialized. Please initialize first."
        )

    if not files:
        raise HTTPException(
            status_code=400,
            detail="No files uploaded"
        )

    # Validate file types
    allowed_types = {'.pdf', '.txt', '.docx'}
    for file in files:
        file_ext = '.' + file.filename.split('.')[-1].lower()
        if file_ext not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {file_ext}. Allowed types: {allowed_types}"
            )

    try:
        logger.info(f"Processing {len(files)} uploaded files")
        success = chatbot_engine.process_documents(files)

        if success:
            return {
                "status": "success",
                "message": f"Successfully processed {len(files)} document(s)",
                "files_processed": [file.filename for file in files]
            }
        else:
            raise HTTPException(
                status_code=400,
                detail="Failed to process documents"
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Document upload failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing documents: {str(e)}"
        )


@app.post("/api/chat", response_model=ChatResponse)
async def chat_with_documents(request: QuestionRequest):
    """Ask a question about the uploaded documents."""
    global chatbot_engine

    if not chatbot_engine:
        raise HTTPException(
            status_code=400,
            detail="Chatbot not initialized"
        )

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        answer, source_docs = chatbot_engine.get_answer(request.question)

        # Format sources for response
        sources = []
        for doc in source_docs:
            sources.append({
                "source": doc.metadata.get("source", "Unknown"),
                "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            })

        return ChatResponse(answer=answer, sources=sources)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat request failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing chat request: {str(e)}"
        )


@app.post("/api/sample-data")
async def load_sample_data():
    """Load sample business data for testing."""
    global chatbot_engine

    if not chatbot_engine:
        raise HTTPException(
            status_code=400,
            detail="Chatbot not initialized"
        )

    try:
        logger.info("Loading sample business documents")
        sample_docs = create_sample_documents()

        # Create or update vectorstore
        if chatbot_engine.vector_manager.vectorstore is None:
            chatbot_engine.vector_manager.create_vectorstore(sample_docs)
        else:
            chatbot_engine.vector_manager.add_documents(sample_docs)

        # Create QA chain
        chatbot_engine._create_qa_chain()

        return {
            "status": "success",
            "message": "Sample business data loaded successfully",
            "documents_loaded": len(sample_docs)
        }

    except Exception as e:
        logger.error(f"Failed to load sample data: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load sample data: {str(e)}"
        )


@app.delete("/api/chat")
async def clear_chat_history():
    """Clear chat history and memory."""
    global chatbot_engine

    if chatbot_engine and chatbot_engine.memory:
        chatbot_engine.memory.clear()
        logger.info("Chat history cleared")

    return {
        "status": "success",
        "message": "Chat history cleared successfully"
    }


# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    ollama_running, models = check_ollama_status()

    return {
        "status": "healthy" if ollama_running else "degraded",
        "ollama_status": "running" if ollama_running else "stopped",
        "available_models": len(models),
        "chatbot_initialized": chatbot_engine is not None
    }


if __name__ == "__main__":
    logger.info("Starting Business Q&A Chatbot API")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )