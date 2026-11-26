"""Loads the Hugging Face model and answers questions from the student's notes.

Kept separate from the Streamlit app so the same code can be tested from the
terminal (check_answers.py).
"""

from transformers import pipeline

# From the Hugging Face Hub: https://huggingface.co/deepset/roberta-base-squad2
# It downloads once (about 500 MB) and then runs on this computer, so no API key is needed.
MODEL_ID = "deepset/roberta-base-squad2"

NOT_IN_NOTES = "I couldn't find that in your notes."


def load_model(model_id: str = MODEL_ID):
    """Download (first time only) and load the model as a question-answering pipeline."""
    return pipeline("question-answering", model=model_id)


def source_line(notes: str, start: int, end: int) -> str:
    """Return the full line of the notes that the answer was taken from."""
    line_start = notes.rfind("\n", 0, start) + 1
    line_end = notes.find("\n", end)
    return notes[line_start: line_end if line_end != -1 else len(notes)].strip()


def answer(qa, notes: str, question: str) -> dict:
    """Find the answer to `question` inside `notes`.

    The model doesn't write new text. It picks the span of the notes that best
    answers the question, or an empty answer if the notes don't contain one
    (handle_impossible_answer=True).
    """
    result = qa(question=question, context=notes, handle_impossible_answer=True)
    if not result["answer"].strip():
        return {"answer": NOT_IN_NOTES, "source": None, "score": result["score"]}
    return {
        "answer": result["answer"].strip(),
        "source": source_line(notes, result["start"], result["end"]),
        "score": result["score"],
    }
