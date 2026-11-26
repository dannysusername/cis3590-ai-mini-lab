"""Study Notes Helper: a Streamlit chatbot that answers questions using only
what your notes say, and shows the line of the notes each answer came from.

Run:  streamlit run app.py
"""

from pathlib import Path

import streamlit as st

from model import MODEL_ID, answer, load_model

SAMPLE_NOTES = (Path(__file__).parent / "sample_notes.txt").read_text()

st.set_page_config(page_title="Study Notes Helper", page_icon="📝")
st.title("📝 Study Notes Helper")
st.caption(f"Model: {MODEL_ID} (Hugging Face), running on this computer")


@st.cache_resource(show_spinner="Loading the model (the first run downloads it)...")
def get_model():
    # cache_resource keeps the model in memory, so it loads once, not on every question.
    return load_model()


qa = get_model()

with st.sidebar:
    st.header("Your notes")
    notes = st.text_area("Paste your notes here", value=SAMPLE_NOTES, height=400)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []

st.session_state.setdefault("messages", [])

if not st.session_state.messages:
    st.info("Ask a question about your notes. Every answer is quoted from the notes, "
            "and if the notes don't have the answer, the bot says so instead of guessing.")


def format_reply(result: dict) -> str:
    if result["source"] is None:
        return result["answer"]
    return f"**{result['answer']}**\n\n> From your notes: \"{result['source']}\""


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your notes")
if question:
    if not notes.strip():
        st.warning("Paste some notes in the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            reply = format_reply(answer(qa, notes, question))
            st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})
