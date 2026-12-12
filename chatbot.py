import os
import random
from pathlib import Path

FALLBACK_RESPONSES = (
    "I couldn't find a reliable answer in my sources. Could you rephrase?",
    "I'm not sure based on the available information. Please try another question.",
    "I don't have enough information to answer that. Could you add some detail?",
)


def create_rag_chain():
    """Build the PDF-backed RAG chain when the chatbot is actually started."""
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.llms import LlamaCpp
        from langchain_community.document_loaders import PyPDFDirectoryLoader
        from langchain_community.vectorstores import Chroma
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import PromptTemplate
        from langchain_core.runnables import RunnablePassthrough
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError as exc:
        raise RuntimeError(
            "Chatbot dependencies are missing. Install them with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    documents_dir = Path(os.environ.get("CHATBOT_PDF_DIR", "data/chatbot_documents"))
    model_path = os.environ.get("CHATBOT_MODEL_PATH")
    vector_store_dir = Path(os.environ.get("CHATBOT_VECTOR_STORE", "chroma_db"))
    if not documents_dir.is_dir():
        raise FileNotFoundError(
            f"Chatbot PDF directory not found: {documents_dir}. "
            "Set CHATBOT_PDF_DIR to a directory containing PDF documents."
        )
    if not model_path or not Path(model_path).is_file():
        raise FileNotFoundError(
            "Set CHATBOT_MODEL_PATH to a local GGUF language model file."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name=os.environ.get(
            "CHATBOT_EMBEDDING_MODEL", "NeuML/pubmedbert-base-embeddings"
        )
    )
    if vector_store_dir.is_dir() and any(vector_store_dir.iterdir()):
        vector_store = Chroma(
            persist_directory=str(vector_store_dir),
            embedding_function=embeddings,
        )
    else:
        documents = PyPDFDirectoryLoader(str(documents_dir)).load()
        if not documents:
            raise ValueError(f"No PDF documents found in {documents_dir}")
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=75
        ).split_documents(documents)
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(vector_store_dir),
        )

    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    llm = LlamaCpp(
        model_path=model_path,
        temperature=0.2,
        max_tokens=1024,
        top_p=0.8,
        n_gpu_layers=int(os.environ.get("CHATBOT_GPU_LAYERS", "0")),
        n_ctx=int(os.environ.get("CHATBOT_CONTEXT_LENGTH", "4096")),
        verbose=False,
    )
    prompt = PromptTemplate.from_template(
        "You are GestureConnect, a helpful assistant. Answer the question using "
        "the context below. If the context does not contain enough information, "
        "say so instead of inventing an answer.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

    def format_documents(documents):
        return "\n\n".join(document.page_content for document in documents)

    return (
        {
            "context": retriever | format_documents,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


def get_fallback_response():
    return random.choice(FALLBACK_RESPONSES)
