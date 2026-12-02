import os
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate

DB_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")

def main():
    embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
    vector_store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    llm = ChatOllama(model="llama3.2:3b", temperature=0)

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "You are an academic AI assistant. Answer the question using ONLY the provided context below. "
                   "If the answer cannot be found in the context, explicitly say: 'I could not find this in the provided documents.'\n\n"
                   "Context:\n{context}"),
        ("human", "{question}")
    ])

    print("--- University Knowledge Assistant (CLI) ---")
    while True:
        query = input("\nAsk a question (or type 'exit'): ").strip()
        if query.lower() == 'exit':
            break
        if not query:
            continue

        retrieved_docs = retriever.invoke(query)
        context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])

        chain = prompt_template | llm
        response = chain.invoke({"context": context_text, "question": query})

        print(f"\nAnswer:\n{response.content}")
        print("\nSources Retrieved:")
        for doc in retrieved_docs:
            src = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", 0)
            print(f"- {os.path.basename(src)} (Page {page + 1})")

if __name__ == "__main__":
    main()