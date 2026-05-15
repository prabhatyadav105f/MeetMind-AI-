from langchain_chroma import Chroma

from langchain_openai import (
    OpenAIEmbeddings
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_core.documents import (
    Document
)

import os
import uuid


CHROMA_DIR = "vector_db"

EMBEDDING_MODEL = (
    "text-embedding-3-small"
)

COLLECTION_NAME = (
    f"meeting_{uuid.uuid4()}"
)


def get_embeddings():

    return OpenAIEmbeddings(

        model=EMBEDDING_MODEL,

        api_key=os.getenv(
            "OPENAI_API_KEY"
        )
    )


def build_vector_store(
        transcript: str
):

    splitter = (
        RecursiveCharacterTextSplitter(

            chunk_size=500,

            chunk_overlap=50
        )
    )

    chunks = splitter.split_text(
        transcript
    )

    documents = [

        Document(

            page_content=chunk,

            metadata={
                "source": f"chunk_{i}"
            }
        )

        for i, chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()

    vector_store = Chroma.from_documents(

        documents=documents,

        embedding=embeddings,

        collection_name=COLLECTION_NAME,

        persist_directory=CHROMA_DIR
    )

    return vector_store


def load_vector_store():

    embeddings = get_embeddings()

    vector_store = Chroma(

        collection_name=COLLECTION_NAME,

        embedding_function=embeddings,

        persist_directory=CHROMA_DIR
    )

    return vector_store


def get_retriever(
        vector_store,
        k: int = 4
):

    return vector_store.as_retriever(

        search_type="similarity",

        search_kwargs={
            "k": k
        }
    )