# Study Notes Helper (CIS 3590 MC4: AI Integration Mini-Lab)

A Streamlit chatbot that answers questions about a student's notes. Every answer is **quoted from the notes**, with the line it came from. If the notes don't have the answer, it says "I couldn't find that in your notes." instead of guessing.

The model runs on your own computer through Hugging Face's `transformers` library, so no API key or account is needed, and your notes never leave the computer.

![The chatbot answering one question from the notes and declining one that isn't in them](screenshots/chat.jpg)

## Model

| | |
|---|---|
| **Model** | [deepset/roberta-base-squad2](https://huggingface.co/deepset/roberta-base-squad2) |
| **Source** | Hugging Face Hub, published by deepset |
| **What it is** | RoBERTa-base (about 125 million parameters), fine-tuned for question answering on SQuAD 2.0 |
| **License** | CC BY 4.0 |
| **Download** | About 500 MB, once |

### Why this model

The task is answering questions from the user's own notes, so the most important thing is **not making things up**. I tried three Hugging Face models:

| Model | Type | Result on my laptop (Intel Mac, 8 GB RAM, no GPU) |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | Generates new text | Fast, but it invented answers. Asked "What year was REST invented?", it said "1996 by Robert C. Martin", which isn't in the notes and isn't true. |
| `Qwen/Qwen2.5-1.5B-Instruct` | Generates new text | Answered correctly, but it needs about 6 GB of memory, so one answer took 7 minutes. Too slow to use. |
| **`deepset/roberta-base-squad2`** | **Finds the answer in the text** | **Under 2 seconds per answer, and it never made anything up in my tests.** |

The chosen model is an **extractive** question-answering model. It doesn't write new sentences. It picks the part of the notes that answers the question. It was trained on SQuAD 2.0, which includes questions that *can't* be answered from the text, so it learned to return "no answer" instead of guessing.

## How the API is used

The app uses the Hugging Face `transformers` **pipeline API** (`model.py`):

```python
from transformers import pipeline

qa = pipeline("question-answering", model="deepset/roberta-base-squad2")
result = qa(question="Which HTTP method creates new data?",
            context=notes,
            handle_impossible_answer=True)
# result = {"answer": "POST", "score": 0.81, "start": 254, "end": 258}
```

- `pipeline(...)` downloads the model from the Hugging Face Hub the first time and caches it in `~/.cache/huggingface`.
- `context` is the notes. The model searches only that text.
- `handle_impossible_answer=True` lets the model return an empty answer when the notes don't contain one. The app shows that as "I couldn't find that in your notes."
- `start` and `end` say where the answer is in the notes. The app uses them to show the full line the answer came from, so the user can check it.
- In Streamlit, `@st.cache_resource` loads the model once instead of on every question.

## How to run

Needs Python 3.12 (see the note in `requirements.txt` about Intel Macs).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py          # the chatbot, opens at http://localhost:8501
python check_answers.py       # the 7 test questions, printed in the terminal
```

The first run downloads the model (about 500 MB). Paste your own notes in the sidebar, or use the sample notes that load by default.

### Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit chatbot: notes in the sidebar, chat in the main area |
| `model.py` | Loads the model, finds the answer, and finds the line of the notes it came from |
| `check_answers.py` | Asks 7 fixed questions and prints PASS or FAIL for each |
| `sample_notes.txt` | Sample class notes on REST APIs and Flask, loaded by default |
| `requirements.txt` | Pinned library versions |

## Testing

`check_answers.py` asks 7 questions about `sample_notes.txt`. Four are answered in the notes. Three are not, so the right reply is "I couldn't find that in your notes."

| Question | In the notes? | Answer | Result |
|---|---|---|---|
| Which HTTP method creates new data? | Yes | POST | PASS |
| What does status code 404 mean? | Yes | the endpoint or item was not found | PASS |
| What does jsonify do? | Yes | turns a Python dictionary into a JSON response | PASS |
| Why might port 5000 not work on a Mac? | Yes | I couldn't find that in your notes. | **FAIL** |
| Who created Flask? | No | I couldn't find that in your notes. | PASS |
| What year was REST invented? | No | I couldn't find that in your notes. | PASS |
| What database does Flask use? | No | I couldn't find that in your notes. | PASS |

**6 of 7 passed.** The one failure missed an answer that *was* in the notes, because the notes say it indirectly ("the AirPlay Receiver also uses port 5000") and the question asks "why." That's the safer kind of mistake: it said it didn't know instead of giving a wrong answer.

## Agile process

I worked in three short iterations. Each one ended with something that ran, and what I learned decided the next step.

**User stories (the backlog):**

| # | User story | Acceptance criteria | Done in |
|---|---|---|---|
| 1 | As a student, I want to ask a question about my notes so that I don't have to reread them. | Answers the 4 test questions that are in the notes | Iteration 1 (3 of 4 pass) |
| 2 | As a student, I want the bot to tell me when my notes don't have the answer so that I don't study wrong information. | Replies "I couldn't find that in your notes." for all 3 unanswerable test questions | Iteration 2 |
| 3 | As a student, I want to see where an answer came from so that I can check it. | Each answer shows the line of the notes it came from | Iteration 3 |
| 4 | As a student, I want a simple web page so that I don't need the terminal. | Streamlit app with notes in the sidebar and a chat box | Iteration 3 |

**Iterations:**

1. **Make it work:** loaded `Qwen2.5-0.5B-Instruct` and answered questions from the terminal. It answered real questions, but it made up answers to questions the notes didn't cover (story 2 failed).
2. **Make it right:** tried the larger `Qwen2.5-1.5B-Instruct`. It stopped making things up, but took 7 minutes per answer on my laptop. Switched to the extractive model `deepset/roberta-base-squad2`, wrote `check_answers.py`, and passed 6 of 7 tests in under 2 seconds each.
3. **Make it usable:** built the Streamlit chatbot, added the source line under each answer, and wrote this README.

**Problems solved along the way:**

- PyTorch no longer makes builds for Intel Macs past version 2.2.2, which needs Python 3.12 or older. I pinned compatible versions in `requirements.txt`.
- My virtual environment broke while it was inside iCloud Drive, because iCloud was syncing its files during the install. The project now lives outside iCloud.

## Open-source: advantages and challenges

Every piece of this project is open source: the model, `transformers`, PyTorch and Streamlit.

| Advantages | Challenges |
|---|---|
| Free: no API key, no per-question cost | Version conflicts: PyTorch dropped Intel Mac support after 2.2.2, so I had to pin older `transformers`, NumPy and pandas versions |
| Private: the notes never leave the computer | The hardware limits the model: the better generative model was too slow on 8 GB of RAM |
| Transparent: the model card states its training data (SQuAD 2.0) and license, so I could judge its limits | Quality varies: the 0.5B model made up facts, so open models need testing before use |
| Easy to swap: changing one line (`MODEL_ID`) tries a different Hugging Face model | No support team: when something breaks, you debug it yourself from docs and error messages |

## Responsible AI reflection

Language models can sound confident while being wrong. My first model claimed REST was invented "in 1996 by Robert C. Martin," which is false, so a student studying from it would learn something untrue. I chose a model that can only quote the user's notes, and every answer shows the line it came from so the user can check it. The tradeoff is that it misses some answers worded indirectly, which I report instead of hiding. **Bias:** the model was trained on SQuAD 2.0, built from English Wikipedia, so it may work worse on notes in other languages, informal writing, or topics Wikipedia covers less. It also repeats whatever the notes say, including mistakes or biased claims, because it can't judge whether they're true. Running it locally keeps students' notes private. Model: deepset/roberta-base-squad2 (CC BY 4.0).
