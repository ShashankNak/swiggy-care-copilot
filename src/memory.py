"""Part E: Session memory with buffer window guard, key facts, and vector recall."""

import re
import numpy as np

from src.rag import cosine_sim
from src.text import embed_texts

MAX_CONTEXT_TOKENS = 150

_NAME_RE = re.compile(r"\b(?:i am|my name is)\s+([A-Z][a-z]+)", re.IGNORECASE)
_CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-z]+)", re.IGNORECASE)
_VALID_ORDER_RE = re.compile(r"\b(ORD\d{6})\b", re.IGNORECASE)


def _count_tokens(text: str) -> int:
    """Approximate tokens as whitespace-separated word count."""
    return len(str(text).split())


class Memory:
    """Multi-part agent memory: bounded buffer view, key facts dict, and vector turn store."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS):
        self.max_context_tokens = max_context_tokens
        self.buffer: list[dict[str, str]] = []
        self.key_facts: dict[str, str] = {}
        self.vector_entries: list[dict] = []
        self.turn_counter: int = 0
        self.last_dropped_turns: int = 0

    def update_key_facts(self, user_text: str) -> None:
        """Extract name, city, and last valid order ID from a user message."""
        name_m = _NAME_RE.search(user_text)
        if name_m:
            self.key_facts["name"] = name_m.group(1).strip().title()

        city_m = _CITY_RE.search(user_text)
        if city_m:
            self.key_facts["city"] = city_m.group(1).strip().title()

        oid_m = _VALID_ORDER_RE.search(user_text)
        if oid_m:
            self.key_facts["last_order_id"] = oid_m.group(1).upper()

    def add_user_turn(self, text: str) -> int:
        """Record a user turn in buffer, key_facts, and vector memory. Returns turn number."""
        self.turn_counter += 1
        self.buffer.append({"role": "user", "text": str(text)})
        self.update_key_facts(text)
        vec = embed_texts([str(text)])[0]
        self.vector_entries.append({
            "turn": self.turn_counter,
            "text": str(text),
            "vector": np.asarray(vec, dtype=np.float32),
        })
        return self.turn_counter

    def add_ai_turn(self, text: str) -> None:
        """Record an AI response in the conversation buffer."""
        self.buffer.append({"role": "AI", "text": str(text)})

    def recall(self, query: str, k: int = 2, exclude_current: bool = True) -> list[dict]:
        """Return top-k most similar past user turns by cosine similarity."""
        candidates = (
            [e for e in self.vector_entries if e["turn"] < self.turn_counter]
            if exclude_current
            else list(self.vector_entries)
        )
        if not candidates:
            return []
        q_vec = embed_texts([query])[0]
        scored = []
        for entry in candidates:
            score = cosine_sim(q_vec, entry["vector"])
            scored.append({
                "turn": entry["turn"],
                "text": entry["text"],
                "score": float(score),
            })
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self) -> tuple[str, int, bool]:
        """Return (history_text, token_count, dropped_older_turns) respecting MAX_CONTEXT_TOKENS."""
        selected: list[str] = []
        total_tokens = 0
        included_count = 0

        for msg in reversed(self.buffer):
            line = f"{msg['role']}: {msg['text']}"
            cost = _count_tokens(line)
            if total_tokens + cost > self.max_context_tokens:
                break
            selected.append(line)
            total_tokens += cost
            included_count += 1

        selected.reverse()
        dropped = len(self.buffer) - included_count
        self.last_dropped_turns = dropped
        return "\n".join(selected), total_tokens, dropped > 0

    def key_facts_summary(self) -> str:
        """Format known key facts safely using .get()."""
        parts = []
        name = self.key_facts.get("name")
        city = self.key_facts.get("city")
        order_id = self.key_facts.get("last_order_id")
        if name:
            parts.append(f"name={name}")
        if city:
            parts.append(f"city={city}")
        if order_id:
            parts.append(f"last_order_id={order_id}")
        return ", ".join(parts) if parts else "none"
