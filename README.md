# ⚡ XYRA AI – Intelligent AI Assistant

XYRA AI is an intelligent AI-powered chatbot built using **Python, Streamlit, LangChain, and Groq**. It combines LLMs, Retrieval-Augmented Generation (RAG), AI agents, and Google Search to provide intelligent and context-aware responses.

## 🚀 Features

- **AI Chatbot:** Powered by Groq's GPT-OSS-20B model.
- **PDF Question Answering:** Upload PDFs and ask questions about their contents.
- **RAG Pipeline:** Retrieves relevant document information using semantic search.
- **Vector Database:** Uses ChromaDB for storing and retrieving document embeddings.
- **AI Agents:** Uses LangChain agents for intelligent tool selection.
- **Google Search:** Retrieves current information using Serper API.
- **Conversation Memory:** Maintains conversational context using LangGraph.
- **Multi-Chat Support:** Create, switch, and delete conversations.
- **PDF Management:** Upload, search, and delete personal documents.
- **Chat Export:** Export conversations as Markdown files.
- **Password Protection:** Secure application access.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core language |
| Streamlit | User interface |
| LangChain | LLM and agent integration |
| LangGraph | Conversation checkpointing |
| Groq | LLM inference |
| GPT-OSS-20B | Language model |
| Hugging Face | Text embeddings |
| ChromaDB | Vector database |
| PyPDF | PDF extraction |
| Google Serper | Web search |

## 🧠 RAG Workflow

1. Upload PDF documents.
2. Extract text using PyPDFLoader.
3. Split text into smaller chunks.
4. Generate embeddings using Hugging Face.
5. Store embeddings in ChromaDB.
6. Retrieve relevant chunks using semantic search.
7. Generate context-aware answers using the Groq LLM.

## ⚙️ Installation

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/XYRA-AI.git
cd XYRA-AI
```

**2. Create a virtual environment**

```bash
python3 -m venv env
source env/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure environment variables**

Create a `.env` file:

```env
APP_PASSWORD=your_secure_password
GROQ_API_KEY=your_groq_api_key
SERPER_API_KEY=your_serper_api_key
```

Get your API keys:

- Groq: https://console.groq.com/keys
- Serper: https://serper.dev/

**5. Run the application**

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## 📂 Project Structure

```text
XYRA-AI/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
│
├── doc_files/
├── chroma_db/
└── documents.json
```

## 🔮 Future Improvements

- Persistent conversation storage.
- Streaming AI responses.
- Support for multiple document formats.
- PDF source citations.
- OCR for scanned documents.
- Advanced RAG with reranking.
- Docker-based deployment.

## 👨‍💻 Author

**Sonu Kumar**

B.Tech – Computer Science and Engineering

National Institute of Technology Silchar

GitHub: https://github.com/YOUR_USERNAME

---

⭐ If you like this project, consider giving it a star!