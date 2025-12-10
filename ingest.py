from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader

# Directory where ChromaDB will store its files
DB_DIR = "vector_db"
# Directory where the user should put their PDFs
DATA_DIR = "data"
# Name of the ChromaDB collection that will store all study chunks
COLLECTION_NAME = "study_docs"

def get_chroma_client():
    """
    Create (or connect to) a persistent ChromaDB client.

    Using PersistentClient means the vector database is stored on disk
    under DB_DIR, so data remains available between runs.
    """
    client = chromadb.PersistentClient(path=DB_DIR)
    return client

def get_collection(client):
    """
    Get or create the collection that will store our document chunks.

    A collection is like a table in the vector DB
    where we store:
      - ids
      - text documents
      - metadata
      - embeddings
    """
    collection = client.get_or_create_collection(COLLECTION_NAME)
    return collection

def load_pdf_text(pdf_path: Path):
    """
    Read all text from a PDF file and return it as a single string.
    """
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        # extract_text() may return None, so we default to ""
        text = page.extract_text() or ""
        pages.append(text)
    # Combine all page texts into one big string
    return "\n".join(pages)

def chunk_text(text: str, max_chars: int = 800):
    """
    Split a long text into smaller chunks of about max_chars characters.
    """
    # Split on newlines, strip whitespace, and drop empty lines
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""

    for p in paragraphs:
        # +1 accounts for a newline when we join paragraphs
        if len(current) + len(p) + 1 <= max_chars:
            # If current is not empty, add a newline before the next paragraph
            current += ("\n" + p) if current else p
        else:
            # current would become too long if we added this paragraph
            if current:
                chunks.append(current)
            # Start a new chunk with the current paragraph
            current = p
    
    if current:
        chunks.append(current)

    return chunks

def ingest_pdfs():
    """
    Main ingestion routine:

    - Look for all PDFs in DATA_DIR
    - Load their text
    - Chunk the text
    - Embed all chunks using a SentenceTransformer model
    - Store chunks + metadata + embeddings in ChromaDB
    """
    data_dir = Path(DATA_DIR)
    pdf_files = list(data_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {data_dir}. Put some PDF's there first ;)")
    
    print(f"Found {len(pdf_files)} PDFs. Loading model and DB...")

    # Connect to the vector DB and ensure the collection exists
    client = get_chroma_client()
    collection = get_collection(client)

    # Load a small, fast embedding model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Lists to collect everything before inserting as a single bulk to Chroma
    all_ids = []
    all_texts = []
    all_metadatas = []

    doc_counter = 0 # How many PDFs we've processed
    chunk_counter = 0 # How many text chunks we've created overall

    for pdf in pdf_files:
        doc_counter += 1
        print(f"\nProcessing {pdf.name} ({doc_counter}/{len(pdf_files)})")

        full_text = load_pdf_text(pdf)
        chunks = chunk_text(full_text)

        # For each chunk, create an id, store its text and metadata
        for i, chunk in enumerate(chunks):
            chunk_id = f"{pdf.stem}_chunk_{i}"
            all_ids.append(chunk_id)
            all_texts.append(chunk)
            all_metadatas.append({"source": pdf.name, "index": i})
            chunk_counter += 1

    print(f"\nCreating embeddings for {chunk_counter} chunks...")
    # Compute embeddings for all text chunks at once (batch encode)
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