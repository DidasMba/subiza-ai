"""The agent's steps: search the knowledge base, ask Gemini, decide on handoff.

Every channel (web widget today, WhatsApp later) calls `SupportAgent.answer()`.
"""

import logging
from collections.abc import Sequence
from typing import Protocol

from app import config, gemini
from app.armor import ModelArmor, screen
from app.handoff import parse_reply
from app.prompts import BLOCKED_REPLY, BUSY_REPLY, NO_MATCH_REPLY, build_prompt
from app.rag import build_store
from app.schemas import ChatResponse, Turn

logger = logging.getLogger(__name__)


class Store(Protocol):
    def query(self, question: str, top_k: int) -> list[dict]: ...


class Model(Protocol):
    def generate_content(self, prompt: str): ...


class SupportAgent:
    def __init__(self, store: Store, model: Model, armor: ModelArmor | None = None):
        self.store = store
        self.model = model
        self.armor = armor

    def answer(self, question: str, history: Sequence[Turn] = ()) -> ChatResponse:
        """Answer a customer question, optionally in the light of earlier turns."""
        question = question.strip()
        history = list(history)[-config.MAX_HISTORY_TURNS:]

        if self.armor:
            # The history comes from the browser too, so it is screened with the question.
            verdict = screen(self.armor.check_question, _screen_text(question, history))
            if verdict and verdict.blocked:
                logger.warning("Model Armor blocked a question (%s)", ", ".join(verdict.filters))
                return _handoff(BLOCKED_REPLY)

        try:
            matches = self.store.query(_search_text(question, history), top_k=config.TOP_K)
        except Exception:
            # Embedding the question is also a Gemini API call.
            logger.exception("Knowledge base search failed")
            return _handoff(BUSY_REPLY)

        if not matches:
            logger.info("No knowledge base match; handing off")
            return _handoff(NO_MATCH_REPLY)

        sources = [m["title"] for m in matches]
        try:
            # GeminiChat fails fast (timeout, no retry) instead of retrying
            # for a minute while rate-limited.
            response = self.model.generate_content(build_prompt(question, matches, history))
            reply, handed_off = parse_reply(response.text)
        except Exception:
            # Rate limit, outage, or a blocked or empty reply.
            logger.exception("Gemini call failed")
            return _handoff(BUSY_REPLY, sources)

        if self.armor:
            verdict = screen(self.armor.check_reply, reply)
            if verdict and verdict.blocked:
                logger.warning("Model Armor blocked a reply (%s)", ", ".join(verdict.filters))
                return _handoff(BLOCKED_REPLY, sources)

        return ChatResponse(reply=reply, handed_off=handed_off, sources=sources)


def _search_text(question: str, history: Sequence[Turn]) -> str:
    """Include the previous customer message so follow-ups ("and on Sunday?") match."""
    previous = next((t.content for t in reversed(history) if t.role == "user"), None)
    return f"{previous}\n{question}" if previous else question


def _screen_text(question: str, history: Sequence[Turn]) -> str:
    return "\n".join([*(t.content for t in history), question])


def _handoff(reply: str, sources: list[str] | None = None) -> ChatResponse:
    return ChatResponse(reply=reply, handed_off=True, sources=sources or [])


def create_agent() -> SupportAgent:
    """Connect to Gemini and embed the knowledge base. Called once at startup."""
    client = gemini.make_client()
    embed_client = client
    if gemini.uses_agent_platform() and config.EMBEDDING_LOCATION != config.GOOGLE_CLOUD_LOCATION:
        embed_client = gemini.make_client(config.EMBEDDING_LOCATION)
    store = build_store(config.KB_PATH, gemini.GeminiEmbedder(embed_client))
    armor = None
    if config.MODEL_ARMOR_TEMPLATE:
        armor = ModelArmor(config.MODEL_ARMOR_TEMPLATE, config.MODEL_ARMOR_MULTI_LANGUAGE)
        logger.info("Model Armor on: %s", config.MODEL_ARMOR_TEMPLATE)
    return SupportAgent(store, gemini.GeminiChat(client), armor)
