from langchain_openai import ChatOpenAI

from langchain_core.prompts import (
    ChatPromptTemplate
)

from langchain_core.output_parsers import (
    StrOutputParser
)

from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda
)

import os


# LOAD LLM
def get_llm():

    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.2,
        api_key=os.getenv("OPENAI_API_KEY")
    )


# GENERIC CHAIN BUILDER
def build_chain(system_prompt: str):

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            system_prompt
        ),

        (
            "human",
            "{transcript}"
        )
    ])

    chain = (

        {
            "transcript":
                RunnablePassthrough()
        }

        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


# EXTRACT ACTION ITEMS
def extract_actionable_items(
        transcript: str
) -> str:

    system_prompt = """
Extract actionable items from the following meeting transcript.

Focus on:
- tasks requiring follow-up
- responsible persons
- deadlines mentioned

Format output as a clear numbered list.

If no actionable items exist,
say:
'No actionable items found.'
"""

    chain = build_chain(system_prompt)

    return chain.invoke(transcript)


# EXTRACT KEY DECISIONS
def extract_key_decisions(
        transcript: str
) -> str:

    system_prompt = """
You are an expert meeting analyst.

From the meeting transcript,
extract all key decisions made.

Format as a numbered list.

If none found say:
'No key decisions found.'
"""

    chain = build_chain(system_prompt)

    return chain.invoke(transcript)


# EXTRACT OPEN QUESTIONS
def extract_questions(
        transcript: str
) -> str:

    system_prompt = """
From the meeting transcript,
extract all unresolved questions
or topics needing follow-up.

Format as a numbered list.

If none found say:
'No open questions found.'
"""

    chain = build_chain(system_prompt)

    return chain.invoke(transcript)