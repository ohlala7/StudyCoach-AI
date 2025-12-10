from sentence_transformers import SentenceTransformer
import chromadb
from pathlib import Path

# Directory where ChromaDB will store its files
DB_DIR = "vector_db"
# Name of the ChromaDB collection that will store all study chunks
COLLECTION_NAME = "study_docs"

def get_chroma_collection():
    """
    Connect to, or create, the persistent ChromaDB collection.

    Returns a ChromaDB collectionDB collection object that stores:
        - text chunks
        - embeddings
        - metadata (PDF name + chunk index)
    """
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection(COLLECTION_NAME)
    return collection

def load_embed_model():
    """
    Load the sentence-transformer embedding model.

    all-MiniLM-L6-v2:
    - Lightweight
    - Fast to run locally
    - High enough quality for academic text similarity
    """
    return SentenceTransformer("all-MiniLM-L6-v2")

def embed_text(model, text: str):
    """
    Convert a text string into a vector embedding.

    Notes:
        `encode()` normally accepts a list of strings.
        We pass `[text]` and then take the first vector.
    """
    return model.encode([text]).tolist()[0]

def retrieve_relevant_chunks(model, query: str, collection, n_results=4):
    """
    Perform vector similarity search to retrieve the top n relevant document chunks.

    Workflow:
        1. Embed the user's query.
        2. Query ChromaDB for the closest stored chunk embeddings.
        3. Return text + associated metadata.
    """
    query_embedding = embed_text(model, query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
    )
    # Chroma returns lists inside lists. We extract the first batch.
    docs = results["documents"][0]
    metadatas = results["metadatas"][0]
    return docs, metadatas

def build_context_string(docs, metadatas):
    """
    Build a single context block from multiple retrieved chunks.

    Each chunk is prefixed with:
        [From <filename>, chunk <index>]

    The chunks are separated with:
        "\n\n-----\n\n"
    """
    parts = []
    for d, m in zip(docs, metadatas):
        header = f"[From {m['source']}, chunk {m['index']}]\n"
        parts.append(header + d)
    # Join all parts with separators so the LLM can clearly differentiate chunks
    context = "\n\n-----\n\n".join(parts)
    return context

def build_qa_prompt(user_question: str, context: str) -> str:
    prompt = f"""
You are a helpful study tutor. Use ONLY the context below to answer the student's question.
If the answer is not in the context, say you are not sure.

CONTEXT:
{context}

QUESTION:
{user_question}

INSTRUCTIONS:
- Explain clearly and simply.
- Use examples when helpful.
- Focus only on what is supported in the context.
"""
    return prompt.strip()

def build_quiz_prompt(topic: str, context: str) -> str:
    prompt = f"""
You are a helpful study assistant. Using ONLY the context below, create a short quiz to help a student study.

CONTEXT:
{context}

TASK:
Create 5 question-answer pairs about: "{topic}"

Rules:
- Use only information from the context.
- Mix question types: definitions, explanations, comparisons.
- Format your answer as:

Q1: ...
A1: ...
Q2: ...
A2: ...
...

If the context does not contain enough information about the topic, say that you don't know.
"""
    return prompt.strip()

def build_summary_prompt(topic: str, context: str):
    prompt = f"""
You are a helpful study assistant. Using ONLY the context below, write a clear summary about: "{topic}".

CONTEXT:
{context}

TASK:
- Summarize the key ideas related to the topic.
- Be concise but cover the important details.
- Use simple language.
- If the context does not contain enough information about the topic, say that you don't know.
"""
    return prompt.strip()