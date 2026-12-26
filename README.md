# RAG-Based University Textbook Chatbot

Upload a textbook chapter as a PDF and ask questions about it. Answers come only from the chapter and show the pages they are based on. Questions the chapter doesn't cover are refused.

![Answer with page references](screenshots/3-answer-with-references.png)

## How it works

PDF → text per page → overlapping chunks → embeddings → FAISS index → top 4 chunks for the question → LLM answer with page references

| Step | Tool |
|---|---|
| PDF text | pypdf |
| Chunks | LangChain `RecursiveCharacterTextSplitter`, 1,000 characters, 200 overlap |
| Embeddings | `all-MiniLM-L6-v2` (Sentence Transformers) |
| Vector index | FAISS, cosine similarity |
| LLM | Ollama (local), Google Gemini or Groq |
| Interface | Streamlit |

## Install

Tested with Python 3.13 on Linux and Python 3.14 on Windows.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS or Linux
python -m pip install -r requirements.txt
```

The first run downloads the embedding model (about 90 MB).

## Choose a language model

**Local, no key.** Install [Ollama](https://ollama.com) (on Windows: `winget install Ollama.Ollama`), reopen the terminal, then run `ollama pull qwen3:0.6b`. This is the model used in the evaluation. To use a larger one, such as `qwen3:4b`, pull it and set `OLLAMA_MODEL` in `.env`.

**API.** Get a key from Google AI Studio (Gemini) or the Groq console. Copy `.env.example` to `.env` and paste the key there, then restart the app. The model then appears in the **AI model** list. Users never see or enter keys. If a model name has been retired, set a current one in `.env`.

**Never upload `.env`.** Git ignores it, but a drag-and-drop upload on the GitHub website does not.

## Run

```bash
python -m streamlit run app.py
```

Upload a PDF, or press **Open the sample chapter**.

## How it avoids made-up answers

A question is refused if any of these checks fails:

1. **Similarity:** the chapter has a passage close enough to the question.
2. **Unknown terms:** the question has no technical word that the chapter never uses.
3. **Prompt:** the LLM finds the answer in the passages.
4. **Support:** no more than 42% of the answer's topic words are missing from the passages.

The limits are `MIN_SCORE` and `MAX_UNSUPPORTED` in `rag_pipeline.py`.

## Evaluate

```bash
python evaluate.py              # run the 36 test questions
python evaluate.py --summary    # show the totals again
python evaluate.py --calibrate  # scores behind the relevance threshold
```

Add `--provider "Google Gemini"` or `--provider Groq` to test another model. Refusals, passages found and answer similarity are measured automatically. Accuracy and relevance of chapter answers are scored by hand in `evaluation/results.csv`; the scores are kept if the model and the answer have not changed.

## Files

- `rag_pipeline.py`: loading, chunking, embedding, retrieval, answering
- `app.py`: Streamlit interface
- `evaluate.py`: test script
- `evaluation/`: questions and results
- `data/chapter.pdf`: sample chapter
- `.streamlit/config.toml`, `static/`: colours and font (Atkinson Hyperlegible, SIL Open Font License)
- `report.docx`: project report

## Licences

The code is under the MIT License (see `LICENSE`). It does not cover the chapter or the font.

`data/chapter.pdf` is adapted from Chapter 8 of *Biology 2e* by Mary Ann Clark, Matthew Douglas and Jung Choi, OpenStax, under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Access the book for free at https://openstax.org/books/biology-2e. The question sets were left out and the pages were laid out again, so page numbers differ from the printed book.
