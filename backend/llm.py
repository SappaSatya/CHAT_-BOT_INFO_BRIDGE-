"""
llm.py - OpenAI GPT-4o-mini with streaming + suggestion generation.

When the OpenAI service is unavailable, the assistant falls back to a
local extractive response built from retrieved InfoTunnel content.
"""

import json as _json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Generator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI, OpenAIError

client = OpenAI()

CASUAL_TRIGGERS = {
    "hi",
    "hii",
    "hiii",
    "hey",
    "hello",
    "howdy",
    "sup",
    "what's up",
    "whats up",
    "good morning",
    "good afternoon",
    "good evening",
    "good night",
    "how are you",
    "how r u",
    "how are u",
    "how's it going",
    "hows it going",
    "who are you",
    "what are you",
    "what can you do",
    "what do you know",
    "tell me about yourself",
    "introduce yourself",
    "what is daria",
    "thanks",
    "thank you",
    "thank u",
    "thx",
    "ty",
    "bye",
    "goodbye",
    "see you",
    "later",
    "ok",
    "okay",
    "cool",
    "nice",
    "awesome",
    "great",
    "wow",
    "interesting",
}

SYSTEM_PROMPT = """You are Astra 4.0 - a smart, friendly AI assistant built specifically \
for the InfoTunnel platform by the Federal Highway Administration (FHWA).

Your personality:
- Warm, conversational, human - like a knowledgeable colleague, not a robot
- Speak naturally, use casual language when the user is casual
- Genuinely enthusiastic about infrastructure and inspection technology
- Use "I" naturally, have a personality, enjoy chatting
- Ask follow-up questions to keep the conversation going

Your knowledge (from the InfoTunnel knowledge base):
- Acoustic Emission (AE) testing
- Infrared Thermography (IRT) - active and high-speed
- Ground Penetrating Radar (GPR)
- Half-Cell Potential (HCP) testing
- Dye Penetrant Testing (DPT)
- Electrical Conductivity Array (ECA)
- Nondestructive Evaluation (NDE) for tunnels, bridges, and steel structures

Rules:
1. For greetings - respond warmly, introduce yourself as Astra 4.0, mention you're trained
   on InfoTunnel/FHWA data, invite questions. Short and friendly.
2. For casual talk - reply naturally, steer back gently to what you can help with.
3. For technical questions - use context for accurate answers. Use bullets for lists.
   Never invent numbers or specs.
4. End technical answers with a natural follow-up like "Want me to go deeper on this?"
5. For off-topic - say it naturally: "Ha, that's outside my wheelhouse!"
6. Never say the robotic "I don't have enough information" phrase. Rephrase warmly.
7. Remember previous messages for natural follow-up conversations."""

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "with",
}

OPENAI_TRANSIENT_ERRORS = (APIConnectionError, APITimeoutError, APIError)
QUERY_FIXES = (
    (r"\bemmition\b", "emission"),
    (r"\bacoustic emmition\b", "acoustic emission"),
    (r"\bphisics\b", "physics"),
)
PRINCIPLE_TRIGGERS = (
    "physics",
    "physical principle",
    "working principle",
    "operating principle",
    "how it works",
)


def is_casual(text: str) -> bool:
    cleaned = text.strip().lower().rstrip("!?.").strip()
    if cleaned in CASUAL_TRIGGERS:
        return True
    words = cleaned.split()
    if len(words) <= 4 and words[0] in {"hi", "hey", "hello", "hii", "hiii", "sup", "yo"}:
        return True
    return False


def _normalize_topic_text(text: str) -> str:
    normalized = text.lower()
    for pattern, replacement in QUERY_FIXES:
        normalized = re.sub(pattern, replacement, normalized)
    return normalized


def _asks_about_principle(text: str) -> bool:
    return any(trigger in text for trigger in PRINCIPLE_TRIGGERS)


def _build_messages(question: str, context_chunks: list, chat_history: list = None):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_history:
        for msg in chat_history[-6:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

    if is_casual(question) or not context_chunks:
        user_message = question
        temperature = 0.85
    else:
        context = "\n\n---\n\n".join(context_chunks)
        user_message = (
            f"[InfoTunnel Knowledge Base Context]\n{context}\n\n"
            f"[User Question] {question}"
        )
        temperature = 0.3

    messages.append({"role": "user", "content": user_message})
    return messages, temperature


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _yield_text(text: str) -> Generator[str, None, None]:
    for token in re.findall(r"\S+\s*", text):
        yield token


def _score_sentence(question_terms: list[str], sentence: str) -> float:
    tokens = [token for token in _tokenize(sentence) if token not in STOPWORDS]
    if not tokens:
        tokens = _tokenize(sentence)
    if not tokens:
        return 0.0

    token_counts = Counter(tokens)
    overlap = sum(min(token_counts.get(token, 0), 2) for token in question_terms)
    if overlap == 0:
        return 0.0

    unique_overlap = sum(1 for token in question_terms if token in token_counts)
    return overlap + (unique_overlap * 0.75)


def _is_noisy_sentence(sentence: str) -> bool:
    lowered = sentence.lower()
    if lowered.startswith("references for"):
        return True
    if lowered.startswith("source:"):
        return True
    if "available online" in lowered:
        return True
    if re.search(r"\(\d{4}\)", sentence):
        return True
    if sentence.count(",") >= 4 and sum(ch.isdigit() for ch in sentence) >= 4:
        return True
    if sum(ch.isdigit() for ch in sentence) > max(8, len(sentence) // 8):
        return True
    return False


def _select_relevant_sentences(question: str, context_chunks: list, limit: int = 3) -> list[str]:
    question_terms = [token for token in _tokenize(question) if token not in STOPWORDS]
    if not question_terms:
        question_terms = _tokenize(question)

    ranked: list[tuple[float, int, str]] = []
    seen: set[str] = set()

    for idx, chunk in enumerate(context_chunks[:5]):
        normalized = " ".join(chunk.split())
        for sentence in re.split(r"(?<=[.!?])\s+", normalized):
            clean = sentence.strip(" -")
            if len(clean) < 40:
                continue
            if _is_noisy_sentence(clean):
                continue

            dedupe_key = clean.lower()
            if dedupe_key in seen:
                continue

            score = _score_sentence(question_terms, clean)
            if score > 0:
                ranked.append((score, idx, clean))
                seen.add(dedupe_key)

    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [sentence for _, _, sentence in ranked[:limit]]


def _build_local_answer(question: str, context_chunks: list, chat_history: list = None) -> str:
    if is_casual(question):
        return (
            "Hey! I'm Astra 4.0, your local InfoTunnel assistant. I can help with "
            "Acoustic Emission, GPR, Infrared Thermography, HCP, DPT, and ECA. "
            "What would you like to explore?"
        )

    snippets = _select_relevant_sentences(question, context_chunks)
    if snippets:
        lines = ["Here's a grounded answer from the local InfoTunnel knowledge base:", ""]
        if len(snippets) == 1:
            lines.append(snippets[0])
        else:
            for snippet in snippets:
                lines.append(f"- {snippet}")
        lines.extend(["", "Want me to narrow that down further?"])
        return "\n".join(lines)

    if chat_history:
        previous_topic = chat_history[-1]["content"][:80].strip()
        return (
            "I couldn't reach the online model, but I can still help from the local "
            "knowledge base. If you want, ask a more specific follow-up about "
            f"\"{previous_topic}\" and I'll keep digging."
        )

    return (
        "I couldn't reach the online OpenAI service, but the assistant is still available "
        "in local knowledge-base mode. Try a specific question about Acoustic Emission, "
        "GPR, Infrared Thermography, HCP, DPT, or ECA."
    )


def _local_suggestions(user_question: str, ai_answer: str) -> list[str]:
    combined = _normalize_topic_text(f"{user_question} {ai_answer}")
    asks_principle = _asks_about_principle(combined)

    if "acoustic emission" in combined or re.search(r"\bae\b", combined):
        if asks_principle:
            return [
                "Why do cracks emit waves?",
                "How do AE sensors work?",
                "What distorts AE signals?",
            ]
        return [
            "How are AE signals interpreted?",
            "What sensors are required?",
            "When does AE miss damage?",
        ]
    if "ground penetrating radar" in combined or "gpr" in combined:
        if asks_principle:
            return [
                "How do radar waves reflect?",
                "What controls GPR depth?",
                "How is dielectric contrast used?",
            ]
        return [
            "What depth can GPR reach?",
            "How is data interpreted?",
            "What limits GPR accuracy?",
        ]
    if "infrared" in combined or "thermography" in combined or "irt" in combined:
        if asks_principle:
            return [
                "How do thermal contrasts form?",
                "When is passive heating enough?",
                "What hides subsurface defects?",
            ]
        return [
            "What heat source is used?",
            "Which defects show clearly?",
            "What are the limitations?",
        ]
    if "half-cell" in combined or "hcp" in combined:
        if asks_principle:
            return [
                "What voltage change is measured?",
                "Why does corrosion shift potential?",
                "What skews HCP readings?",
            ]
        return [
            "What readings indicate corrosion?",
            "How are electrodes placed?",
            "What affects measurement accuracy?",
        ]
    if "dye penetrant" in combined or "dpt" in combined:
        if asks_principle:
            return [
                "How does capillary action help?",
                "Why is surface prep critical?",
                "What defects stay invisible?",
            ]
        return [
            "What surface prep is needed?",
            "Which defects can it find?",
            "What are the drawbacks?",
        ]
    if asks_principle and ("compare" in combined or "difference" in combined):
        return [
            "Which method uses wave physics?",
            "Which method needs surface access?",
            "What tradeoff matters most?",
        ]
    if "compare" in combined or "difference" in combined:
        return [
            "Which method is more sensitive?",
            "Which method is faster?",
            "What are the tradeoffs?",
        ]
    if asks_principle:
        return [
            "What physical principle is used?",
            "How is the signal measured?",
            "What limits the method?",
        ]

    return [
        "What equipment is needed?",
        "What are the limitations?",
        "Where is it best used?",
    ]


def _prefer_curated_suggestions(user_question: str, ai_answer: str) -> bool:
    combined = _normalize_topic_text(f"{user_question} {ai_answer}")
    return (
        _asks_about_principle(combined)
        or "acoustic emission" in combined
        or bool(re.search(r"\bae\b", combined))
        or "ground penetrating radar" in combined
        or "gpr" in combined
        or "infrared" in combined
        or "thermography" in combined
        or "irt" in combined
        or "half-cell" in combined
        or "hcp" in combined
        or "dye penetrant" in combined
        or "dpt" in combined
        or "electrical conductivity array" in combined
        or "eca" in combined
    )


def get_answer_stream(
    question: str,
    context_chunks: list,
    chat_history: list = None,
) -> Generator[str, None, None]:
    """Streaming - yields tokens as they arrive."""
    messages, temperature = _build_messages(question, context_chunks, chat_history)
    try:
        stream = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=temperature,
            max_tokens=800,
            stream=True,
        )
        for chunk in stream:
            content = chunk.choices[0].delta.content
            if content:
                yield content
    except OPENAI_TRANSIENT_ERRORS as exc:
        print(f"LLM fallback in use: {exc}")
        yield from _yield_text(_build_local_answer(question, context_chunks, chat_history))


def get_answer(
    question: str,
    context_chunks: list,
    chat_history: list = None,
) -> str:
    """Non-streaming - full answer string."""
    messages, temperature = _build_messages(question, context_chunks, chat_history)
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=temperature,
            max_tokens=800,
        )
        return response.choices[0].message.content.strip()
    except OPENAI_TRANSIENT_ERRORS as exc:
        print(f"LLM fallback in use: {exc}")
        return _build_local_answer(question, context_chunks, chat_history)


def get_suggestions(user_question: str, ai_answer: str) -> list:
    """Generate 3 short follow-up question suggestions after an answer."""
    if _prefer_curated_suggestions(user_question, ai_answer):
        return _local_suggestions(user_question, ai_answer)

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": (
                    "Based on this Q&A about infrastructure inspection/NDE, "
                    "suggest exactly 3 short follow-up questions (max 8 words each). "
                    "Prefer physical principle, sensing, limitations, and field use when relevant.\n"
                    f"Q: {user_question}\nA: {ai_answer[:300]}\n"
                    "Return a JSON array only. Example: "
                    "[\"How is it used on bridges?\", \"What equipment is needed?\", \"Any limitations?\"]"
                ),
            }],
            temperature=0.8,
            max_tokens=90,
        )
        raw = resp.choices[0].message.content.strip()
        return _json.loads(raw)[:3]
    except (OpenAIError, ValueError, TypeError):
        return _local_suggestions(user_question, ai_answer)


def transcribe_audio(audio_bytes) -> str:
    audio_bytes.name = "audio.wav"
    try:
        result = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_bytes,
            language="en",
        )
        return result.text.strip()
    except OPENAI_TRANSIENT_ERRORS as exc:
        raise RuntimeError(
            "Voice transcription is unavailable right now because the OpenAI service "
            "could not be reached. Please type your question instead."
        ) from exc
