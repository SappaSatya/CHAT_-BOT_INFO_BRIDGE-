import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from backend.llm import get_answer_stream, get_suggestions, transcribe_audio
from backend.retriever import search
from database.db import (
    create_conversation,
    get_messages,
    init_db,
    save_message,
    update_conversation_title,
)

st.set_page_config(
    page_title="AI Assistant - Astra 4.0",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    #MainMenu, footer, header { visibility: hidden; }
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapseButton"] {
        display: none;
    }

    .main .block-container {
        padding: 1.2rem 1rem 2rem !important;
        max-width: 860px;
    }

    section[data-testid="stSidebar"] {
        background: #0D0F1A;
        border-right: 1px solid #1E2130;
    }

    [data-testid="stChatInput"] textarea {
        border-radius: 12px !important;
        border: 1.5px solid #252840 !important;
        background: #161825 !important;
        font-size: 0.95rem !important;
        padding: 12px 16px !important;
    }

    [data-testid="stChatInput"] textarea:focus {
        border-color: #4F8BF9 !important;
        box-shadow: 0 0 0 2px rgba(79,139,249,0.15) !important;
    }

    [data-testid="stExpander"] {
        background: #10121E;
        border: 1px solid #1E2130;
        border-radius: 10px;
        margin-top: 2px;
    }

    details summary { font-size: 0.75rem; color: #4B5563; }

    .voice-box {
        background: #0F172A;
        border: 1.5px solid #3B82F6;
        border-radius: 10px;
        padding: 12px 14px;
        font-size: 0.85rem;
        color: #93C5FD;
        margin: 8px 0 6px;
        line-height: 1.55;
    }

    .voice-note {
        font-size: 0.68rem;
        color: #374151;
        margin-top: 5px;
    }

    .sugg-label {
        font-size: 0.72rem;
        color: #4B5563;
        margin: 12px 0 6px;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    .pg-title { font-size: 1.15rem; font-weight: 700; color: #E5E7EB; }
    .pg-sub   { font-size: 0.78rem; color: #4B5563; margin-bottom: 10px; }

    [data-testid="stAudioInput"] > div > div:last-child > div:last-child {
        display: none !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

WELCOME = (
    "Hello! I am **Astra 4.0**, your AI assistant for the **InfoTunnel** platform "
    "by the Federal Highway Administration (FHWA).\n\n"
    "I can help most with:\n\n"
    "- Acoustic Emission (AE) testing and signal interpretation\n"
    "- Physical principles behind AE, GPR, IRT, HCP, DPT, and ECA\n"
    "- Bridge, tunnel, and steel inspection topics\n"
    "- Comparing how different NDE methods work in practice\n\n"
    "Ask about how a method works, what physics it relies on, or where it fits best "
    "in the field, and I will dig into the knowledge base with you."
)

init_db()


def _new_session():
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.conversation_id = create_conversation(st.session_state.session_id)
    st.session_state.voice_pending = None
    st.session_state.voice_state = "idle"
    st.session_state.audio_key = 0
    st.session_state.suggestions = []
    st.session_state._quick_query = None


for key, value in [
    ("session_id", None),
    ("conversation_id", None),
    ("voice_pending", None),
    ("voice_state", "idle"),
    ("audio_key", 0),
    ("suggestions", []),
    ("_quick_query", None),
]:
    if key not in st.session_state:
        st.session_state[key] = value

if st.session_state.session_id is None:
    _new_session()
if st.session_state.conversation_id is None:
    st.session_state.conversation_id = create_conversation(st.session_state.session_id)

with st.sidebar:
    st.markdown("### Astra 4.0")
    st.caption("InfoTunnel - AE and NDE Physics Assistant")
    st.divider()

    if st.button("New Conversation", use_container_width=True, type="primary"):
        _new_session()
        st.rerun()

    st.divider()
    st.markdown("#### Voice Input")
    st.caption("Record, transcribe, then send")

    audio_input = st.audio_input(
        "Record",
        key=f"audio_{st.session_state.audio_key}",
        label_visibility="collapsed",
    )

    if audio_input is not None and st.session_state.voice_state == "idle":
        with st.spinner("Transcribing..."):
            try:
                text = transcribe_audio(audio_input)
                st.session_state.voice_pending = text
                st.session_state.voice_state = "transcribed"
                st.session_state.audio_key += 1
            except Exception as exc:
                st.error(f"Transcription failed: {exc}")
        st.rerun()

    if st.session_state.voice_state == "transcribed" and st.session_state.voice_pending:
        st.markdown(
            (
                f'<div class="voice-box">"{st.session_state.voice_pending}"'
                '<div class="voice-note">Transcription complete. Click Send to submit.</div></div>'
            ),
            unsafe_allow_html=True,
        )

        left, right = st.columns([3, 1])
        with left:
            if st.button("Send", use_container_width=True, type="primary", key="voice_send"):
                st.session_state._quick_query = st.session_state.voice_pending
                st.session_state.voice_pending = None
                st.session_state.voice_state = "idle"
                st.rerun()
        with right:
            if st.button("Clear", use_container_width=True, key="voice_clear"):
                st.session_state.voice_pending = None
                st.session_state.voice_state = "idle"
                st.rerun()

    st.divider()
    st.markdown("#### Quick Questions")
    quick_questions = [
        "What is the physical principle behind Acoustic Emission?",
        "How do AE sensors detect stress waves?",
        "What causes acoustic emission during crack growth?",
        "Compare AE and GPR by physical principle",
        "What are the main limits of AE testing?",
    ]
    for question in quick_questions:
        label = question[:36] + ("..." if len(question) > 36 else "")
        if st.button(label, key=f"qq_{question}", use_container_width=True):
            st.session_state._quick_query = question
            st.rerun()

st.markdown('<p class="pg-title">AI Assistant</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="pg-sub">Ask anything about acoustic emission, NDE physical principles, '
    'infrastructure inspection, bridges, and tunnels.</p>',
    unsafe_allow_html=True,
)

messages = get_messages(st.session_state.conversation_id)

if not messages:
    with st.chat_message("assistant"):
        st.markdown(WELCOME)

for msg in messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if st.session_state.suggestions and not st.session_state._quick_query:
    st.markdown('<p class="sugg-label">You might want to ask:</p>', unsafe_allow_html=True)
    cols = st.columns(len(st.session_state.suggestions))
    for col, suggestion in zip(cols, st.session_state.suggestions):
        with col:
            if st.button(suggestion, key=f"sugg_{hash(suggestion)}", use_container_width=True):
                st.session_state._quick_query = suggestion
                st.session_state.suggestions = []
                st.rerun()

query = None

if st.session_state._quick_query:
    query = st.session_state._quick_query
    st.session_state._quick_query = None

text_input = st.chat_input("Ask me anything...")
if text_input:
    query = text_input
    st.session_state.suggestions = []

if query:
    with st.chat_message("user"):
        st.markdown(query)
    save_message(st.session_state.conversation_id, "user", query)

    if not messages:
        update_conversation_title(st.session_state.session_id, query)

    try:
        with st.spinner("Thinking..."):
            retrieved = search(query, k=5)
            chunks = [item["content"] for item in retrieved]

        history = get_messages(st.session_state.conversation_id)[:-1]

        with st.chat_message("assistant"):
            answer = st.write_stream(get_answer_stream(query, chunks, history))

            if retrieved and not all(len(item["content"]) < 50 for item in retrieved):
                with st.expander("Sources"):
                    for idx, item in enumerate(retrieved, 1):
                        st.markdown(f"**{idx}.** `{item['source']}`")
                        preview = item["content"][:220]
                        if len(item["content"]) > 220:
                            preview += "..."
                        st.caption(preview)

        save_message(st.session_state.conversation_id, "assistant", answer)
        st.session_state.suggestions = get_suggestions(query, answer)
    except Exception:
        fallback_answer = (
            "I ran into a temporary issue while answering that, so I could not finish "
            "the reply. Please try again, or ask a narrower question about a specific "
            "NDE method."
        )
        with st.chat_message("assistant"):
            st.markdown(fallback_answer)
        save_message(st.session_state.conversation_id, "assistant", fallback_answer)
        st.session_state.suggestions = []

    st.rerun()
