from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all

from summarize import (
    summarize,
    generate_title
)

from meeting_extractor import (
    extract_key_decisions,
    extract_actionable_items,
    extract_questions
)

from Rag_engine import (
    build_rag_chain,
    ask_question
)

load_dotenv()


# MAIN PIPELINE
def run_pipeline(
        source: str,
        language: str = "english"
):

    print("\n🚀 Starting AI Video Assistant...\n")

    # STEP 1 — AUDIO PROCESSING
    print("🎵 Processing audio/video...")

    chunks = process_input(source)

    print(f"✅ Audio ready — {len(chunks)} chunk(s) created.\n")

    # STEP 2 — TRANSCRIPTION
    print("📝 Transcribing audio...")

    transcript = transcribe_all(
        chunks,
        language=language
    )

    print("✅ Transcription completed.\n")

    # STEP 3 — SUMMARY
    print("📋 Generating summary...")

    summary = summarize(transcript)

    print("✅ Summary generated.\n")

    # STEP 4 — TITLE
    print("📌 Generating title...")

    title = generate_title(transcript)

    print("✅ Title generated.\n")

    # STEP 5 — EXTRACTIONS
    print("🔑 Extracting key decisions...")

    key_decisions = extract_key_decisions(
        transcript
    )

    print("✅ Key decisions extracted.\n")

    print("🛠️ Extracting actionable items...")

    actionable_items = extract_actionable_items(
        transcript
    )

    print("✅ Actionable items extracted.\n")

    print("❓ Extracting open questions...")

    open_questions = extract_questions(
        transcript
    )

    print("✅ Open questions extracted.\n")

    # STEP 6 — BUILD RAG
    print("🧠 Building RAG pipeline...")

    rag_chain = build_rag_chain(
        transcript
    )

    print("✅ RAG pipeline ready.\n")

    return {

        "title": title,

        "transcript": transcript,

        "summary": summary,

        "key_decisions": key_decisions,

        "actionable_items": actionable_items,

        "open_questions": open_questions,

        "rag_chain": rag_chain
    }


# CLI ENTRY POINT
if __name__ == "__main__":

    try:

        print("=" * 60)
        print("🎥 AI VIDEO ASSISTANT")
        print("=" * 60)

        # USER INPUT
        source = input(
            "\nEnter YouTube URL or local file path:\n> "
        ).strip()

        language = input(
            "\nLanguage (english/hinglish) [default: english]:\n> "
        ).strip()

        if not language:
            language = "english"

        # RUN PIPELINE
        result = run_pipeline(
            source,
            language
        )

        # DISPLAY RESULTS
        print("\n" + "=" * 60)

        print(f"\n📌 TITLE:\n")
        print(result["title"])

        print(f"\n📋 SUMMARY:\n")
        print(result["summary"])

        print(f"\n🛠️ ACTIONABLE ITEMS:\n")
        print(result["actionable_items"])

        print(f"\n🔑 KEY DECISIONS:\n")
        print(result["key_decisions"])

        print(f"\n❓ OPEN QUESTIONS:\n")
        print(result["open_questions"])

        print("\n" + "=" * 60)

        # RAG CHAT MODE
        print(
            "\n💬 Chat with your meeting "
            "(type 'exit' to quit)\n"
        )

        rag_chain = result["rag_chain"]

        while True:

            question = input("You: ").strip()

            if question.lower() in [
                "exit",
                "quit",
                "q"
            ]:
                print("\n👋 Goodbye!")
                break

            if not question:
                continue

            print("\n🤖 Thinking...\n")

            answer = ask_question(
                rag_chain,
                question
            )

            print(f"🤖 Assistant:\n{answer}\n")

    except Exception as e:

        print("\n❌ ERROR OCCURRED\n")

        print(str(e))