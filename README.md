# StudyCoach AI

StudyCoach AI is a local, privacy friendly study assistant that helps you learn from **your own PDFs and notes**.

You can:
- Upload PDF study material (lecture notes, articles, chapters)
- Ask questions about the content (Q&A mode)
- Generate practice quizzes
- Get summaries of topics
- All powered by **RAG (Retrieval-Augmented Generation)** and a **local LLM using Ollama**.

---

## Features

- Ingest PDFs and split them into semantic chunks
- Generate vector embeddings with `sentence-transformers`
- Store and query your chunks using **ChromaDB** (vector database)
- Retrieve the most relevant chunks for a question
- Build prompts that:
  - Answer questions based only on your material
  - Generate quizzes
  - Summarize topics
- Use a **local LLM** (`llama3.2:1b` via Ollama) to answer
- Simple web UI built with **Streamlit**

---

## Tech Stack

- **Python**
- **SentenceTransformers** – `all-MiniLM-L6-v2` for text embeddings  
- **ChromaDB** – vector database for storing/retrieving document chunks  
- **PyPDF2** – PDF text extraction  
- **Ollama** – local LLM backend (`llama3.2:1b`)  
- **Streamlit** – web interface

---

## Project Structure

```bash
studycoach-ai/
  ├── app.py              # Streamlit UI
  ├── main.py             # CLI interface (optional)
  ├── core.py             # Shared logic: retrieval, prompts, etc.
  ├── ingest.py           # Script to ingest PDFs into ChromaDB
  ├── data/               # Put your PDFs here
  ├── vector_db/          # ChromaDB persistent storage
  ├── requirements.txt
  └── README.md
```

---

## How to Run It
**1. Create and activate virtual environment (example with conda)**

```bash
conda create -n studycoach python=3.11
conda activate studycoach
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Install Ollama and pull the model**
1.	Install Ollama from the official site.
2.	Pull the model:
```bash
ollama pull llama3.2:1b
```

**4. Add PDFs to data/**
Copy your study PDFs into the data folder, e.g.:
```bash
data/
  ├── psychology_ch1.pdf
  ├── probability_notes.pdf
  ```

**5. Run ingestion**
```bash
python ingest.py
```
This will:
- 	Read all PDFs in data/
-	Split them into chunks
- 	Create embeddings
-	Store them in ChromaDB under vector_db/

**6. Run the web app**
```bash
streamlit run app.py
```

---

## How It Works (High-Level)

### 1. Ingestion phase (`ingest.py`)

- Extract text from each PDF  
- Break it into chunks (~800 characters)  
- Encode each chunk into a vector using `all-MiniLM-L6-v2`  
- Store:
  - id  
  - text  
  - metadata (source file, chunk index)  
  - embedding  
- Stored in a persistent ChromaDB collection (`study_docs`)

---

### 2. Query phase (`app.py` + `core.py`)

- You type a question or topic  
- We encode your query with the same embedding model  
- ChromaDB finds the most similar chunks  
- We build a prompt with:
  - Those chunks as **CONTEXT**  
  - Your question/topic  
- We send the prompt to a local LLM via:

```bash
ollama run llama3.2:1b
```
- LLM returns:
  - an answer  
  - a quiz  
  - or a summary  

- We show you:
  - The answer  
  - The source chunks used  

---

## Current Modes
In the UI, you can choose:
- Q&A – Ask a question about your material
- Quiz – Generate 5 Q&A pairs on a topic
- Summary – Summarize a concept using your PDFs

---

## Future Improvements / Roadmap
- Separate knowledge by course (Psychology, Probability, ML, etc.)
- Allow uploading PDFs directly from the web UI
- Add flashcard export (e.g. for Anki)
- Add conversation history
- Support switching between different Ollama models
- Dockerize the app for easy deployment

---

## Why This Project?
This project is part of my journey into ML/AI engineering.
It demonstrates:
- Working with embeddings and vector search
- Building a RAG pipeline
- Integrating a local LLM (Ollama)
- Building a usable UI for a real-world use case (studying)