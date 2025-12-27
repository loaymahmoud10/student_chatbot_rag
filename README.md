# 📚 Student Chatbot RAG with Groq & PDF Upload

A conversational Retrieval-Augmented Generation (RAG) web app built in **Streamlit**.  
Upload PDFs, DOCX, or TXT files, ask questions, and receive context-aware answers grounded in those documents.  
Supports per-session memory, history, and Groq LLMs.

---

## 🚀 Features
- 📂 Upload multiple PDFs/DOCX/TXT files
- 🔎 Automatic text chunking, embedding (MiniLM), and storage in FAISS/Chroma
- 💬 Conversational RAG with history-aware answers
- 🔑 Secure runtime API key input (Groq)
- 🧠 Session-based memory
- 📜 Optional chat history viewer

---

## 🛠️ Setup

### 1. Clone the repo
```bash
git clone https://github.com/loaymahmoud10/student_chatbot_rag
cd student_chatbot_rag

2. Create & activate virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

3. Install dependencies
pip install -r requirements.txt

4. Run the app
streamlit run app.py

🔑 Usage

Enter your Groq API Key in the text box.

Upload PDFs/DOCX/TXT (optional, you can chat without documents).

Ask questions in the chat input.

Toggle "Show Chat History" to view previous messages

⚙️ Notes

Default embedding model: all-MiniLM-L6-v2

Default vector store: FAISS (can be swapped to Chroma)

Tested with Python 3.10+

No API key is saved to disk (Streamlit st.session_state only)