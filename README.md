# ⚡ XYRA AI – Intelligent AI Assistant

**An AI-powered conversational assistant combining Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), AI agents, and web search.**

XYRA AI is an intelligent chatbot built using Python, Streamlit, LangChain, LangGraph, and Groq. It allows users to interact with AI, upload and query PDF documents, retrieve relevant information through semantic search, and access real-time information using Google Search.

The application combines document-based question answering, conversational memory, and intelligent tool selection to provide context-aware responses through an interactive chat interface.

## ✨ Features

- **AI-Powered Chatbot:** Generate intelligent responses using Groq's GPT-OSS-20B model.
- **PDF Question Answering:** Upload PDF documents and ask questions about their contents.
- **Retrieval-Augmented Generation (RAG):** Retrieve relevant document chunks using semantic similarity search.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **AI Agents:** Use LangChain agents to intelligently select and execute available tools.
- **Web Search Integration:** Retrieve up-to-date information using Google Search through Serper API.
- **Conversational Memory:** Maintain conversation context using LangGraph checkpointing.
- **Multi-Chat Support:** Create, switch between, and delete multiple conversations.
- **Document Management:** Upload, search, and manage personal PDF documents.
- **Chat Export:** Export conversations as Markdown files.
- **Password Protection:** Restrict access to the application using password authentication.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web interface |
| LangChain | LLM integration and agent development |
| LangGraph | Conversation memory and checkpointing |
| Groq | Fast LLM inference |
| GPT-OSS-20B | Large Language Model |
| Hugging Face | Text embedding generation |
| Sentence Transformers | Semantic text embeddings |
| ChromaDB | Vector storage and similarity search |
| PyPDF / PyPDFLoader | PDF text extraction |
| Google Serper API | Web search integration |

## 🧠 How RAG Works in XYRA AI

XYRA AI uses Retrieval-Augmented Generation to answer questions using information from uploaded PDF documents.

**RAG Pipeline:**

1. **Document Upload:** Users upload PDF documents.
2. **Text Extraction:** Extract text using PyPDFLoader.
3. **Text Chunking:** Divide extracted text into smaller, manageable chunks.
4. **Embedding Generation:** Convert text chunks into numerical vectors using Hugging Face embeddings.
5. **Vector Storage:** Store embeddings in ChromaDB.
6. **Semantic Retrieval:** Find relevant document chunks based on the user's question.
7. **Answer Generation:** Provide retrieved context to the Groq LLM to generate relevant answers.

## 🔄 Application Workflow

```text
             User
               |
               v
       Streamlit Interface
               |
               v
        LangChain Agent
               |
        +------+------+
        |             |
        v             v
   PDF Search      Google Search
        |             |
        v             v
     ChromaDB      Serper API
        |             |
        +------+------+
               |
               v
          Groq LLM
               |
               v
       Context-Aware Answer
               |
               v
        Chat Interface
```

## 📂 Project Structure

```text
XYRA-AI/
│
├── app/
│   ├── xyraai.py     # Main Streamlit application
│   ├── documents.json      # Document metadata
│   └── chroma_db/          # Persistent ChromaDB storage
│
├── requirements.txt        # Python dependencies
├── .gitignore              # Git ignored files
├── README.md               # Project documentation
└── .env                    # Environment variables (not committed)
```

**Note:** The ChromaDB directory is generated and maintained by the application. It is excluded from Git when configured in `.gitignore`.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sonukrnw1234-glitch/XYRA-AI.git
cd XYRA-AI
```

### 2. Create a Virtual Environment

```bash
python3 -m venv env
```

Activate it:

**macOS / Linux**
```bash
source env/bin/activate
```

**Windows**
```bash
env\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory:

```env
APP_PASSWORD=your_secure_password
GROQ_API_KEY=your_groq_api_key
SERPER_API_KEY=your_serper_api_key
```

Obtain your API keys:

- Groq API: https://console.groq.com/keys
- Serper API: https://serper.dev/

**Important:** Never upload your `.env` file or API keys to GitHub.

### 5. Run the Application

From the project root directory:

```bash
streamlit run app/xyraAi.py
```

Open the following URL in your browser:

```text
http://localhost:8501
```

## 🔐 Security

- Password-protected application access.
- API credentials managed through environment variables.
- Sensitive configuration files excluded using `.gitignore`.
- API keys should be configured securely when deploying the application.

## 🚀 Future Improvements

- Persistent conversation storage across application restarts.
- Streaming AI responses for improved user experience.
- Support for additional document formats.
- Source citations and page references in PDF answers.
- OCR support for scanned documents.
- Advanced RAG with reranking.
- Docker-based deployment.
- Improved authentication and user management.

## 👨‍💻 Author

**Sonu Kumar**

B.Tech – Computer Science and Engineering  
National Institute of Technology Silchar

- GitHub: https://github.com/sonukrnw1234-glitch
- Project Repository: https://github.com/sonukrnw1234-glitch/XYRA-AI

---

⭐ If you find XYRA AI useful, consider giving this repository a star!