from langchain_openai import ChatOpenAI

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

import os


# LLM
def get_llm():

    return ChatOpenAI(
       model="gpt-4o-mini",
        temperature=0.2,
        api_key=os.getenv("OPENAI_API_KEY")
    )


# SPLIT TRANSCRIPT
def split_transcript(
        transcript: str
) -> list:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )

    return splitter.split_text(transcript)


# SUMMARIZE
def summarize(
        transcript: str
) -> str:

    llm = get_llm()

    # MAP STEP
    map_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Summarize this portion of a meeting transcript concisely. Focus on key points, decisions, and action items. Avoid filler content."
        ),

        (
            "human",
            "{text}"
        ),
    ])

    map_chain = (
            map_prompt
            | llm
            | StrOutputParser()
    )

    # SPLIT INTO CHUNKS
    chunks = split_transcript(transcript)

    # SUMMARIZE EACH CHUNK
    chunk_summaries = [
        map_chain.invoke({"text": chunk})
        for chunk in chunks
    ]

    # COMBINE SUMMARIES
    combined = "\n\n".join(chunk_summaries)

    # REDUCE STEP
    combined_prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """You are an assistant that summarizes meeting transcripts.

Here are the summaries of different portions of the transcript."""
        ),

        (
            "human",
            "{summaries}"
        ),

        (
            "system",
            """Now create a concise overall summary that captures:

- main discussion points
- decisions made
- action items

Focus on clarity and brevity."""
        )
    ])

    overall_summary_chain = (
            combined_prompt
            | llm
            | StrOutputParser()
    )

    return overall_summary_chain.invoke({
        "summaries": combined
    })

def generate_title(transcript:str)->str:
    llm=get_llm()
    prompt=ChatPromptTemplate.from_messages([
        ("system","Generate a concise and descriptive title for this meeting transcript.")
        ,("human","{transcript}")
    ])
    title_chain=(
        prompt
        | llm
        | StrOutputParser()
    )
    return title_chain.invoke({"transcript":transcript})
    