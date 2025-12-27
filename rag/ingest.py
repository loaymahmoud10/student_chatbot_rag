# rag/ingest.py
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from pathlib import Path

PERSIST_DIR = Path(".chroma/student-rag")
PERSIST_DIR.mkdir(parents=True, exist_ok=True)

def ingest_pdfs(pdf_paths: list[str], chunk_size: int = 1000, chunk_overlap: int = 200):
    """
    Load PDFs, split into chunks, embed, and store in Chroma.
    """
    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings()
    
    # Initialize or load Chroma vectorstore
    vectordb = Chroma(persist_directory=str(PERSIST_DIR), embedding_function=embeddings)

    # Load and split documents
    all_docs = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        chunks = splitter.split_documents(docs)
        all_docs.extend(chunks)
    
    # Add chunks to vectorstore
    if all_docs:
        vectordb.add_documents(all_docs)
        vectordb.persist()
    
    return vectordb
