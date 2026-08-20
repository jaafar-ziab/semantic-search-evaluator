"""Document indexing: chunking, embedding, and ChromaDB storage."""
import streamlit as st

from config import VECTOR_STORE_DIR
from utils.naming import collection_name_for


@st.cache_resource(show_spinner=False)
def get_chroma_client():
    import chromadb
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))


@st.cache_resource(show_spinner=False)
def get_embedding_model(model_name: str):
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=model_name)


def index_document(
    docs,
    model_name: str,
    chunk_size: int,
    chunk_overlap: int,
    similarity_metric: str,
) -> tuple:
    """Chunk, embed, and persist documents in a fresh ChromaDB collection.

    The similarity metric must be declared at collection creation; ChromaDB
    does not support changing it afterwards.
    Returns (vector_store, number_of_chunks).
    """
    from langchain_chroma import Chroma
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    client = get_chroma_client()
    embedding_model = get_embedding_model(model_name)
    collection_name = collection_name_for(model_name, chunk_size, chunk_overlap, similarity_metric)

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    vector_store = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": similarity_metric},
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    vector_store.add_documents(chunks)
    return vector_store, len(chunks)
