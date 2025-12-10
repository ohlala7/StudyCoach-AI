from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader

DB_DIR = "vector_db"
DATA_DIR = "data"
COLLECTION_NAME = "study_docs"

def get_chroma_client():
    client = chromadb.PersistentClient(path=DB_DIR)
    return client

def get_collection(client):
    collection = client.get_or_create_collection(COLLECTION_NAME)
    return collection

def load_pdf_text(pdf_path: Path):
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n".join(pages)

def chunk_text(text: str, max_chars: int = 800):
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""

    for p in paragraphs:
        if len(current) + len(p) + 1 <= max_chars:
            current += ("\n" + p) if current else p
        else:
            if current:
                chunks.append(current)
            current = p
    
    if current:
        chunks.append(current)

    return chunks

def ingest_pdfs():
    data_dir = Path(DATA_DIR)
    pdf_files = list(data_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {data_dir}. Put some PDF's there first ;)")
    
    print(f"Found {len(pdf_files)} PDFs. Loading model and DB...")

    client = get_chroma_client()
    collection = get_collection(client)

    model = SentenceTransformer("all-MiniLM-L6-v2")

    all_ids = []
    all_texts = []
    all_metadatas = []

    doc_counter = 0
    chunk_counter = 0

    for pdf in pdf_files:
        doc_counter += 1
        print(f"\nProcessing {pdf.name} ({doc_counter}/{len(pdf_files)})")

        full_text = load_pdf_text(pdf)
        chunks = chunk_text(full_text)

        for i, chunk in enumerate(chunks):
            chunk_id = f"{pdf.stem}_chunk_{i}"
            all_ids.append(chunk_id)
            all_texts.append(chunk)
            all_metadatas.append({"source": pdf.name, "index": i})
            chunk_counter += 1

    print(f"\nCreating embeddings for {chunk_counter} chunks...")
    embeddings = model.encode(all_texts).tolist()

    print("Storing in ChromaDB...")
    collection.add(
        ids=all_ids,
        documents=all_texts,
        metadatas=all_metadatas,
        embeddings=embeddings,
    )

    print(f"Done! Ingested {chunk_counter} chunks from {doc_counter} documents.")

if __name__ == "__main__":
    ingest_pdfs()