import streamlit as st
from sentence_transformers import SentenceTransformer
import subprocess
from core import (
    get_chroma_collection,
    retrieve_relevant_chunks,
    build_context_string,
    build_qa_prompt,
    build_quiz_prompt,
    build_summary_prompt,
)

# Use this to load once to not cause lag. This way it is loaded once, then saved and called when necessary.
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_collection():
    return get_chroma_collection()

def call_llm(prompt: str, model_name: str = "llama3.2:1b"):
    result = subprocess.run(
        ["ollama", "run", model_name],
        input=prompt,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        return f"Error from Ollama:\n{result.stderr[:500]}"
    
    return result.stdout.strip()

def main():
    st.set_page_config(page_title="StudyCoach AI", page_icon="📚")
    st.title("StudyCoach AI")
    st.write(
        "Ask questions, generate quizzes, or request summaries based on your ingested study PDFs."
    )

    st.sidebar.header("Settings")
    mode = st.sidebar.radio(
        "Mode",
        options=["Q&A", "Quiz", "Summary"],
        index=0,
        help="Choose what you want StudyCoach AI to do",
    )

    n_results = st.sidebar.slider(
        "Number of chunks to retrieve",
        min_value=2,
        max_value=8,
        value=4,
        help="How many text chunks from your PDFs to give the model as context.",
    )

    st.sidebar.write("---")
    st.sidebar.write(
        "Make sure you've already ingested PDFs"
    )

    st.write("Ask a question or type a topic")

    if mode == "Q&A":
        placeholder = "e.g. Explain gradient descent."
        button_label = "Get Answer"
    elif mode == "Quiz":
        placeholder = "e.g. Gradient descent."
        button_label = "Generate Quiz"
    else:
        placeholder = "e.g. Summarize gradient descent."
        button_label = "Summarize"

    user_input = st.text_area(
        "Your question / topic:",
        placeholder=placeholder,
        height=100,
    )

    if st.button(button_label):
        if not user_input.strip():
            st.warning("Please type a question or topic first.")
            return
        
        with st.spinner("Loading model and database..."):
            model = load_model()
            collection= load_collection()

        with st.spinner("Retrieving relevant chunks for your PDFs..."):
            docs, metas = retrieve_relevant_chunks(
                model, user_input, collection, n_results=n_results
            )
            context = build_context_string(docs, metas)
        
        if mode == "Q&A":
            prompt = build_qa_prompt(user_input, context)
        elif mode == "Quiz":
            prompt = build_quiz_prompt(user_input, context)
        else:
            prompt = build_summary_prompt(user_input, context)

        with st.spinner("Asking the LLM (Ollama)..."):
            answer = call_llm(prompt)

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Sources used")
        for d, m in zip(docs, metas):
            with st.expander(f"{m['source']}, (chunk {m['index']})"):
                st.write(d)

if __name__ == "__main__":
    main()