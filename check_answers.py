"""Tests the chatbot on fixed questions and prints PASS or FAIL for each.

Four questions are answered in sample_notes.txt. Three are not, so the right
reply is "I couldn't find that in your notes." Those three check that the
model doesn't make things up.

Run:  python check_answers.py
"""

from pathlib import Path

from model import NOT_IN_NOTES, answer, load_model

NOTES = (Path(__file__).parent / "sample_notes.txt").read_text()

# (question, text the answer must contain)
TESTS = [
    ("Which HTTP method creates new data?", "post"),
    ("What does status code 404 mean?", "not found"),
    ("What does jsonify do?", "json"),
    ("Why might port 5000 not work on a Mac?", "airplay"),
    ("Who created Flask?", NOT_IN_NOTES.lower()),
    ("What year was REST invented?", NOT_IN_NOTES.lower()),
    ("What database does Flask use?", NOT_IN_NOTES.lower()),
]

qa = load_model()
passed = 0
for question, expected in TESTS:
    result = answer(qa, NOTES, question)
    ok = expected in result["answer"].lower()
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'}  {question}  ->  {result['answer']}")
print(f"\n{passed}/{len(TESTS)} passed")
