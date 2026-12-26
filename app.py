"""Streamlit interface. Run with: python -m streamlit run app.py"""
import hashlib
import html
import io
import re
from pathlib import Path

import openai
import streamlit as st

import rag_pipeline as rag

SAMPLE = Path(__file__).parent / "data" / "chapter.pdf"
SAMPLE_QUESTIONS = [
    "What is a granum?",
    "Why does chlorophyll look green?",
    "What are the three stages of the Calvin cycle?",
    "What is photorespiration?",
]

STYLE = """<style>
.block-container {max-width: 760px; padding-top: 3.5rem;}
h1 {font-size: 2.9rem !important; line-height: 1.1 !important; letter-spacing: -0.02em;}
.lead {font-size: 1.2rem; line-height: 1.55; max-width: 34em; margin-bottom: .6rem;}
.passage {border-left: 3px solid #C3D0DD; padding-left: 1rem; margin: 0 0 1.4rem; line-height: 1.6;}
.passage b {display: block; margin-bottom: .2rem;}
mark {background: #FFE066; color: inherit; padding: .1em .15em; border-radius: 2px;
      box-decoration-break: clone; -webkit-box-decoration-break: clone;}
.chapter-name {font-size: 1.15rem; font-weight: 700; overflow-wrap: anywhere;}
.st-key-examples button, .st-key-examples button > div {justify-content: flex-start; text-align: left;}
[data-testid="stCaptionContainer"] {color: inherit; opacity: .82;}
[data-testid="stCaptionContainer"] p {color: inherit;}
</style>"""

st.set_page_config(page_title="Textbook Chatbot", page_icon="📘")
st.html(STYLE)
state = st.session_state
state.setdefault("messages", [])


@st.cache_resource(show_spinner="Getting ready. The first time can take a few minutes.")
def get_embeddings():
    return rag.load_embeddings()


@st.cache_data
def sample_id() -> str:
    return hashlib.md5(SAMPLE.read_bytes()).hexdigest() if SAMPLE.exists() else ""


def open_chapter(name: str, data: bytes):
    """Read and index a chapter, then start a new conversation."""
    try:
        with st.spinner("Reading the chapter..."):
            pages = rag.load_pdf(io.BytesIO(data))
            chunks = rag.split_pages(pages)
            index = rag.build_index(chunks, get_embeddings())
    except Exception as error:
        st.error(f"This PDF could not be read. Try another file. Details: {error}")
        return
    is_sample = hashlib.md5(data).hexdigest() == sample_id()
    state.update(
        index=index,
        messages=[],
        chapter="Photosynthesis (sample chapter)" if is_sample else name,
        size=f"{len(pages)} pages, split into {len(chunks)} passages",
        is_sample=is_sample,
    )
    st.rerun()


def mark_closest_part(passage: str, answer: str, longest: int = 30) -> str:
    """Highlight the part that shares the most topic words with the answer.

    This is normally one sentence. Glossaries have no full stops, so a very long
    "sentence" is narrowed down to the best 15 words inside it.
    """
    target = rag.stems(rag.words_in(answer) - rag.STOPWORDS)

    def shared(words):
        return len(rag.stems(rag.words_in(" ".join(words))) & target)

    sentences = [s.split() for s in re.split(r"(?<=[.?!])\s+", passage)]
    best = max(range(len(sentences)), key=lambda i: shared(sentences[i]))
    words = [w for s in sentences for w in s]
    start = sum(len(s) for s in sentences[:best])
    end = start + len(sentences[best])
    if not shared(words[start:end]):
        return html.escape(passage)
    if end - start > longest:
        start = max(range(start, end - 14), key=lambda i: shared(words[i:i + 15]))
        end = start + 15
    before, middle, after = (
        html.escape(" ".join(part)) for part in (words[:start], words[start:end], words[end:])
    )
    return f"{before} <mark>{middle}</mark> {after}"


def show_answer(message: dict):
    st.write(message["content"])
    sources = message.get("sources")
    if not sources:
        st.caption("Only questions covered by this chapter are answered.")
        return
    pages = ", ".join(str(p) for p in sorted({s["page"] for s in sources}))
    with st.expander(f"Check the textbook: pages {pages}", icon=":material/menu_book:"):
        st.caption("The part closest to the answer is highlighted in each passage.")
        for s in sources:
            text = mark_closest_part(s["text"], message["content"])
            st.html(
                f'<div class="passage"><b>Page {s["page"]} '
                f'(similarity {s["score"]:.2f})</b>{text}</div>'
            )


def explain_error(error: Exception, provider: str, model: str) -> str:
    local = rag.PROVIDERS[provider]["key_name"] is None
    if local and isinstance(error, openai.APIConnectionError):
        return "Ollama is not running. Open Ollama from the Start menu, then ask again."
    if local and isinstance(error, openai.NotFoundError):
        return f"The model is not installed. In a terminal, run: ollama pull {model}"
    if isinstance(error, openai.AuthenticationError):
        return "This model is not available: its API key in the .env file was not accepted."
    if isinstance(error, openai.RateLimitError):
        return "The API limit has been reached. Wait a little, then ask again."
    return f"The AI model did not answer. Details: {error}"


# ---------- Sidebar ----------
with st.sidebar:
    if "index" in state:
        st.markdown("Your chapter")
        st.html(f'<div class="chapter-name">{html.escape(state.chapter)}</div>')
        st.caption(state.size)
        if st.button("Clear conversation", width="stretch", icon=":material/delete:"):
            state.messages = []
        if st.button("Open another chapter", width="stretch", icon=":material/upload_file:"):
            del state["index"]
            state.messages = []
            st.rerun()

    # API keys are read from .env, so users only choose a model.
    provider = st.selectbox(
        "AI model", rag.available_providers(),
        format_func=lambda name: f"{rag.PROVIDERS[name]['model']} ({name})",
    )
    model = rag.PROVIDERS[provider]["model"]

# ---------- Welcome screen ----------
if "index" not in state:
    st.title("Ask your textbook a question")
    st.html(
        '<p class="lead">Add a chapter and ask about it in your own words. '
        "Each answer comes from the chapter and shows "
        "<mark>the pages to check</mark>.</p>"
    )
    upload = st.file_uploader("Your chapter (PDF with selectable text)", type="pdf")
    st.write("No chapter ready? Try one about photosynthesis.")
    use_sample = st.button(
        "Open the sample chapter", type="primary", disabled=not SAMPLE.exists()
    )
    if use_sample:
        open_chapter("Sample chapter", SAMPLE.read_bytes())
    elif upload:
        open_chapter(upload.name, upload.getvalue())
    st.stop()

# ---------- Chat ----------
AVATARS = {"user": ":material/person:", "assistant": ":material/menu_book:"}
question = st.chat_input("Type your question here")
question = state.pop("example", None) or question

if not state.messages and not question:
    st.title("What do you want to know?")
    if state.is_sample:
        st.html(
            '<p class="lead">Type a question in the box below, or click one of these. '
            "The last one is not in the chapter, so it should be refused.</p>"
        )
        with st.container(key="examples"):
            for example in SAMPLE_QUESTIONS:
                if st.button(example, width="stretch"):
                    state.example = example
                    st.rerun()
    else:
        st.html(
            '<p class="lead">Type a question in the box below. Asking about one term '
            "or process works best, such as “What is ...?” or “How does ... work?”</p>"
        )

for message in state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        if message["role"] == "assistant":
            show_answer(message)
        else:
            st.write(message["content"])

if question:
    history = list(state.messages)
    state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.write(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("Searching the chapter..."):
                llm = rag.make_llm(provider)
                result = rag.answer_question(state.index, llm, question, history)
        except Exception as error:
            state.messages.pop()
            st.error(explain_error(error, provider, model))
            st.stop()
        reply = {
            "role": "assistant",
            "content": result.text,
            "sources": [
                {"page": d.metadata["page"], "score": s, "text": d.page_content}
                for d, s in result.sources
            ],
        }
        state.messages.append(reply)
        show_answer(reply)
