🎥 Video-Context-ChatbotYouTube: AI-Powered Video Q/A Assistant

Video-Context-Chatbot YouTube enables intelligent, context-aware Q&A over YouTube video transcripts.
It combines semantic embeddings, vector search, and a lightweight LLM to deliver precise responses grounded strictly in the video content.

🚀 Features
 
Automatic transcript extraction from YouTube links

Text chunking for long-form processing

Semantic retrieval using FAISS + Sentence-T5 embeddings

Answer generation using TinyLlama via HuggingFace

Prompting enforces context-only responses (no hallucinations)

Interactive Streamlit UI

🏗️ Tech Stack
Category	Tools
Programming	Python
Frameworks	LangChain, Streamlit
Models	TinyLlama (LLM), Sentence-T5 (Embeddings)
Libraries	FAISS, Transformers, SentenceTransformers
Methods	Semantic search, vector indexing, RAG

⚙️ Setup
 ---> git clone https://github.com/<your-username>/Video-Context-Chatbot.git
 ---> cd Video-Context-Chatbot
 ---> pip install -r requirements.txt
 ---> streamlit run app.py

📊 Highlights

YouTube transcript processed into 1,000-token chunks for high recall

Accurate answers retrieved directly from relevant transcript segments

Real-time response generation using a lightweight local LLM

Optimized pipeline for smooth Q&A flow over long videos

🖼️ Architecture
flowchart TD
    A[YouTube URL] --> B[Transcript Fetching]
    B --> C[Chunking]
    C --> D[Sentence-T5 Embeddings]
    D --> E[FAISS Vector Store]
    E --> F[Semantic Retrieval]
    F --> G[Prompting]
    G --> H[TinyLlama LLM]
    H --> I[Final Answer]

⚡ Summary

Video-Context-Chatbot YouTube brings together retrieval + relevance + generation to enable a fast, transcript-grounded AI assistant for any YouTube video.