import streamlit as st
import uuid
from rag.pipeline import Pipeline

# ---------------- Streamlit Layout ----------------
st.set_page_config(page_title="📚 Student Chatbot RAG (Groq)", layout="wide")
st.title("📚 Chatbot with Groq & Optional PDFs")

# ---------------- Session State ----------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "docs_processed" not in st.session_state:
    st.session_state.docs_processed = False

# ---------------- API Key Input ----------------
api_key = st.text_input("🔑 Enter your Groq API key:", type="password")

if api_key:
    # Initialize pipeline only once
    if st.session_state.pipeline is None:
        st.session_state.pipeline = Pipeline(api_key=api_key, session_id=st.session_state.session_id)

    pipeline: Pipeline = st.session_state.pipeline

    # ---------------- File Upload ----------------
    uploaded_files = st.file_uploader(
        "📂 Upload PDFs, DOCX, or TXT (optional, skip to chat directly):",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files and not st.session_state.docs_processed:
        with st.spinner("Processing uploaded documents..."):
            pipeline.load_documents(uploaded_files)
            pipeline.create_vectorstore()
            pipeline.create_qa_chain()
        st.session_state.docs_processed = True
        st.success("✅ Documents processed! You can now ask questions about them.")

    # ---------------- Chat Input ----------------
    query = st.text_input("💬 Ask a question or start chatting:")

    if query:
        with st.spinner("Thinking..."):
            answer = pipeline.run(query)
        st.markdown(f"**🤖 Assistant:** {answer}")

    # ---------------- Chat History Viewer ----------------
    if st.checkbox("📜 Show chat history"):
        history = pipeline.memory.load_memory_variables({}).get("chat_history", [])
        if not history:
            st.info("No history yet.")
        else:
            for item in history:
                if isinstance(item, dict):
                    if item.get("input"):
                        st.markdown(f"**You:** {item['input']}")
                    if item.get("output"):
                        st.markdown(f"**Assistant:** {item['output']}")
                elif hasattr(item, "content") and hasattr(item, "type"):
                    role = "You" if getattr(item, "type", "") == "human" else "Assistant"
                    st.markdown(f"**{role}:** {item.content}")
                elif isinstance(item, str):
                    st.markdown(f"**Message:** {item}")
                else:
                    st.markdown(f"**Message:** {str(item)}")

else:
    st.warning("⚠️ Please enter your Groq API key to continue.")
