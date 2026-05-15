import whisper
import os

WHISPER_MODEL = os.getenv(
    "WHISPER_MODEL",
    "small"
)

_model = None


def load_model():

    global _model

    if _model is None:

        print(
            f"Loading Whisper model '{WHISPER_MODEL}'..."
        )

        _model = whisper.load_model(
            WHISPER_MODEL
        )

    return _model


def transcribe_audio(
        chunk_path: str,
        translate: bool = False
) -> str:

    model = load_model()

    task = (
        "translate"
        if translate
        else "transcribe"
    )

    result = model.transcribe(
        chunk_path,
        task=task,
        fp16=False
    )

    return result["text"]


def transcribe_all(
        chunks: list,
        language: str = "english"
) -> str:

    full_transcript = ""

    translate = (
        language.lower() == "english"
    )

    for chunk in chunks:

        print(f"Transcribing {chunk}...")

        transcript = transcribe_audio(
            chunk,
            translate=translate
        )

        full_transcript += transcript + "\n"

    print("Transcription complete.")

    return full_transcript