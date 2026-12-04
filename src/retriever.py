from langchain_chroma import Chroma

from src.ingest import (
    CHROMA_DIR,
    COLLECTION_NAME,
    get_embeddings,
    load_documents,
)

TOP_K = 4


def get_retriever():
    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )

    # On a fresh server the index folder is empty, so build it once here,
    # using the same document loading as ingest.py.
    if vectordb._collection.count() == 0:
        docs = load_documents()
        if docs:
            vectordb.add_documents(docs)

    return vectordb.as_retriever(search_kwargs={"k": TOP_K})