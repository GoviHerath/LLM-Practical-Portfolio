import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate

DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")

st.set_page_config(page_title="University Knowledge Assistant", page_icon="📚", layout="wide")
st.title("📚 University Knowledge Assistant (RAG)")

@st.cache_resource
def get_vector_store():
    embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
    return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

@st.cache_resource
def get_llm():
    return ChatOllama(model="llama3.2:3b", temperature=0)

vector_store = get_vector_store()
llm = get_llm()

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are an academic AI assistant. Answer the question using ONLY the provided context below. "
               "If the answer cannot be found in the context, explicitly say: 'I could not find this in the provided documents.'\n\n"
               "Context:\n{context}"),
    ("human", "{question}")
])

with st.sidebar:
    st.header("Upload Additional Document")
    uploaded_file = st.file_uploader("Choose a PDF, DOCX, or TXT file", type=["pdf", "docx", "txt"])
    if uploaded_file is not None and st.button("Ingest Document"):
        with st.spinner("Processing and indexing document..."):
            suffix = os.path.splitext(uploaded_file.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            try:
                if suffix == ".pdf":
                    loader = PyMuPDFLoader(tmp_path)
                elif suffix == ".docx":
                    loader = Docx2txtLoader(tmp_path)
                else:
                    loader = TextLoader(tmp_path, encoding="utf-8")

                docs = loader.load()
                for d in docs:
                    d.metadata["source"] = uploaded_file.name

                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
                chunks = splitter.split_documents(docs)
                vector_store.add_documents(chunks)
                st.success(f"Added {len(chunks)} chunks from {uploaded_file.name}!")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input("Ask a question about your course documents...")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            retriever = vector_store.as_retriever(search_kwargs={"k": 4})
            retrieved_docs = retriever.invoke(query)
            context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
            chain = prompt_template | llm
            response = chain.invoke({"context": context_text, "question": query})

            sources_lines = []
            for doc in retrieved_docs:
                src = os.path.basename(doc.metadata.get("source", "Unknown"))
                page = doc.metadata.get("page", 0)
                sources_lines.append(f"- {src} (Page {page + 1})")

            full_response = f"{response.content}\n\n**Sources Retrieved:**\n" + "\n".join(sources_lines)
            st.markdown(full_response)
            st.session_state.messages.append({"role": "assistant", "content": full_response})