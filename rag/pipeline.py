import os
import tempfile
from typing import Any, List

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import HumanMessage, AIMessage


class Pipeline:
    def __init__(self, api_key: str, session_id: str, model_name: str = "llama-3.1-8b-instant"):
        self.api_key = api_key
        self.session_id = session_id

        # memory stores conversation. we always save plain strings to it.
        self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

        # LLM client
        self.llm = ChatGroq(groq_api_key=self.api_key, model_name=model_name, temperature=0)

        # RAG/state
        self.docs = None
        self.vectorstore = None
        self.retriever = None
        self.qa_chain = None

    # --- ingestion ---
    def load_documents(self, uploaded_files: List[Any]):
        docs = []
        for f in uploaded_files:
            # Save the uploaded file to a temporary path
            suffix = os.path.splitext(f.name)[-1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(f.getbuffer())
                tmp_path = tmp_file.name

            try:
                if suffix == ".pdf":
                    loader = PyPDFLoader(tmp_path)
                elif suffix == ".docx":
                    loader = Docx2txtLoader(tmp_path)
                elif suffix == ".txt":
                    loader = TextLoader(tmp_path)
                else:
                    continue

                docs.extend(loader.load())
            finally:
                # Always clean up the temp file
                os.remove(tmp_path)

        self.docs = docs
        return docs

    def create_vectorstore(self):
        if not self.docs:
            raise ValueError("No documents loaded. Call load_documents() first.")
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vectorstore = FAISS.from_documents(self.docs, embeddings)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
        return self.vectorstore

    def create_qa_chain(self):
        if not self.retriever:
            raise ValueError("Retriever not initialized. Call create_vectorstore() first.")
        self.qa_chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm, retriever=self.retriever, memory=self.memory
        )
        return self.qa_chain

    # --- helpers ---
    def _extract_text(self, resp: Any) -> str:
        """Robust extractor for various LangChain / Groq response shapes."""
        if hasattr(resp, "generations"):  # LangChain result object
            try:
                gen = resp.generations[0][0]
                if hasattr(gen, "message") and hasattr(gen.message, "content"):
                    return gen.message.content
                if hasattr(gen, "text"):
                    return gen.text
                return str(gen)
            except Exception:
                return str(resp)

        if isinstance(resp, list) and len(resp) > 0:  # list of messages
            first = resp[0]
            if hasattr(first, "content"):
                return "".join(getattr(x, "content", str(x)) for x in resp)
            return str(first)

        if isinstance(resp, dict):  # dict-like response
            if "choices" in resp:
                try:
                    return "".join(
                        c.get("delta", {}).get("content", "") or "" for c in resp.get("choices", [])
                    )
                except Exception:
                    pass
            return resp.get("content") or resp.get("message") or str(resp)

        if hasattr(resp, "content"):
            return resp.content

        return str(resp)

    # --- main run ---
    def run(self, query: str) -> str:
        history = self.memory.load_memory_variables({}).get("chat_history", [])
        messages_for_model: List[Any] = []

        for item in history:
            if isinstance(item, dict):
                if item.get("input"):
                    messages_for_model.append(HumanMessage(content=str(item["input"])))
                if item.get("output"):
                    messages_for_model.append(AIMessage(content=str(item["output"])))
            elif hasattr(item, "content") and hasattr(item, "type"):
                if getattr(item, "type", "human") == "human":
                    messages_for_model.append(HumanMessage(content=item.content))
                else:
                    messages_for_model.append(AIMessage(content=item.content))
            elif isinstance(item, str):
                messages_for_model.append(HumanMessage(content=item))
            else:
                messages_for_model.append(HumanMessage(content=str(item)))

        messages_for_model.append(HumanMessage(content=str(query)))

        if self.qa_chain:
            result = self.qa_chain({"question": query})
            answer_text = result.get("answer") if isinstance(result, dict) else None
            if not answer_text:
                answer_text = self._extract_text(result)
        else:
            resp = self.llm(messages_for_model)
            answer_text = self._extract_text(resp)

        self.memory.save_context({"input": str(query)}, {"output": str(answer_text)})
        return answer_text
