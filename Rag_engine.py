from langchain_openai import ChatOpenAI

from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda
)

from langchain_core.prompts import (
    ChatPromptTemplate
)

from langchain_core.output_parsers import (
    StrOutputParser
)

from vector_store import (
    build_vector_store,
    load_vector_store,
    get_retriever
)

import os


def get_llm():

    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.2,
        api_key=os.getenv(
            "OPENAI_API_KEY"
        )
    )


def format_docs(docs):

    return "\n\n".join([

        doc.page_content

        for doc in docs
    ])


def get_prompt():

    return ChatPromptTemplate.from_messages([

        (
            "system",
            """
You are an expert meeting assistant.

Answer the user's question based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Always be concise and precise.

Context from meeting transcript:

{context}
"""
        ),

        (
            "human",
            "{question}"
        )
    ])


def build_rag_chain(
        transcript: str
):

    vector_store = build_vector_store(
        transcript
    )

    retriever = get_retriever(
        vector_store,
        k=4
    )

    llm = get_llm()

    prompt = get_prompt()

    rag_chain = (

        {
            "context":
                retriever
                | RunnableLambda(
                    format_docs
                ),

            "question":
                RunnablePassthrough()
        }

        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def load_rag_chain():

    vector_store = load_vector_store()

    retriever = get_retriever(
        vector_store,
        k=4
    )

    llm = get_llm()

    prompt = get_prompt()

    rag_chain = (

        {
            "context":
                retriever
                | RunnableLambda(
                    format_docs
                ),

            "question":
                RunnablePassthrough()
        }

        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def ask_question(
        rag_chain,
        question: str
) -> str:

    print(f"Question: {question}")

    answer = rag_chain.invoke(
        question
    )

    return answer