from sentence_transformers import SentenceTransformer
from core import (
    get_chroma_collection,
    retrieve_relevant_chunks,
    build_context_string,
    build_qa_prompt,
    build_quiz_prompt,
    build_summary_prompt,
)

import subprocess

def call_llm(prompt: str, model_name="llama3.2:1b"):
    """
    Send a prompt to a local LLM using the Ollama CLI.

    Notes:
        - `subprocess.run` executes a terminal command from Python.
        - We pipe the prompt into `ollama run <model>` via stdin.
        - `capture_output=True` ensures we capture stdout and stderr.
    """
    result = subprocess.run(
        ["ollama", "run", model_name], # CLI command: ollama run <model_name>
        input=prompt, # Prompt fed to stdin
        text=True, # Treat input/output as text, not bytes
        capture_output=True # Capture stdout and stderr for processing
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    # Return only the model's text output
    return result.stdout.strip()

def main():
    """
    Command-line interface version of the StudyCoach AI.

    This file is optional once the Streamlit UI is used,
    but it's useful for debugging and CLI usage.
    """
    print("Loading model and database...")
    # Load embedding model used for chunk + query encoding
    model = SentenceTransformer("all-MiniLM-L6-v2")
    # Connect to ChromaDB collection storing all vector embeddings
    collection = get_chroma_collection()

    while True:
        print("\nChoose mode: 'qa' for questions, 'quiz' for practice, 'summary' to summarize or 'exit' to quit:")
        mode = input("> ").strip().lower()
        if mode == "exit":
            break
        if mode not in {"qa", "quiz", "summary"}:
            print("Unkown mode. Please type 'qa', 'quiz', 'summary' or 'exit'.")
            continue

        print("\nType your question/topic (or 'back to change mode):")
        query = input("> ").strip()
        if query.lower() == "back":
            continue
        
        # Retrieve top n relevant chunks using vector similarity search
        docs, metas = retrieve_relevant_chunks(model, query, collection, n_results=4)
        # Build a formatted context block from retrieved chunks
        context = build_context_string(docs, metas)
        if mode == "qa":
            prompt = build_qa_prompt(query, context)
        elif mode == "quiz":
            prompt = build_quiz_prompt(query, context)
        else:
            prompt = build_summary_prompt(query, context)

        print("\nSending to LLM...\n")
        answer = call_llm(prompt)
        print("\nAnswer:\n")
        print(answer)

        print("\nSources used:\n")
        for d, m in zip(docs, metas):
            print(f"-{m['source']} (chunk{m['index']})")

if __name__ == "__main__":
    main()