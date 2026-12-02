import os
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DOCS_DIR = os.path.join(os.path.dirname(__file__), "documents")
DB_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")

def load_documents_from_folder(folder_path):
    documents = []
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        return documents

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        if file.endswith(".pdf"):
            loader = PyMuPDFLoader(file_path)
            documents.extend(loader.load())
        elif file.endswith(".docx"):
            loader = Docx2txtLoader(file_path)
            documents.extend(loader.load())
        elif file.endswith(".txt"):
            loader = TextLoader(file_path, encoding="utf-8")
            documents.extend(loader.load())
    return documents

def run_ingestion():
    print(f"Loading documents from {DOCS_DIR}...")
    raw_docs = load_documents_from_folder(DOCS_DIR)
    if not raw_docs:
        print("No documents found in documents folder!")
        return

    print(f"Loaded {len(raw_docs)} document pages/sections.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    chunks = text_splitter.split_documents(raw_docs)
    print(f"Created {len(chunks)} text chunks.")

    embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    print("Ingestion completed successfully and ChromaDB updated!")

if __name__ == "__main__":
    run_ingestion()