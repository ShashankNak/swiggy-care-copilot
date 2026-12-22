"""Part D: Policy handbook chunking, manual cosine similarity, plain-file store, and retrieval."""

import json
import re
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity

from src.text import STOP_WORDS, embed_texts

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
POLICY_PATH = RAW_DIR / "policies.md"
STORE_META_PATH = PROCESSED_DIR / "policy_chunks.json"
STORE_VECS_PATH = PROCESSED_DIR / "policy_vectors.npy"

FIXED_CHUNK_SIZE = 200
_SECTION_RE = re.compile(r"^##\s+(P\d{2})\s*-\s*(.+)$", re.MULTILINE)


def load_policy_text(path: Path | None = None) -> str:
    """Read the raw policies.md handbook text."""
    return (path or POLICY_PATH).read_text(encoding="utf-8")


def chunk_by_section(text: str | None = None) -> list[dict]:
    """Split policies.md into exactly one chunk per policy section (P01 to P12)."""
    content = text if text is not None else load_policy_text()
    matches = list(_SECTION_RE.finditer(content))
    chunks = []
    for i, m in enumerate(matches):
        pid = m.group(1).strip()
        title = m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        body = content[start:end].strip()
        chunks.append({
            "id": pid,
            "title": title,
            "text": f"{pid} - {title}: {body}",
            "body": body,
        })
    return chunks


def chunk_fixed_size(text: str | None = None, size: int = FIXED_CHUNK_SIZE) -> list[dict]:
    """Split the full handbook text into fixed-size character windows."""
    content = text if text is not None else load_policy_text()
    chunks = []
    for idx, start in enumerate(range(0, len(content), size), start=1):
        piece = content[start : start + size]
        chunks.append({
            "id": f"F{idx:02d}",
            "start": start,
            "end": start + len(piece),
            "text": piece,
        })
    return chunks


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity manually via dot product and vector magnitudes."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def verify_cosine_sim(vectors: np.ndarray, n_pairs: int = 24) -> float:
    """Compare manual cosine_sim against sklearn on >=20 pairs and return max abs diff."""
    rng = np.random.default_rng(42)
    max_diff = 0.0
    count = len(vectors)
    for _ in range(n_pairs):
        i, j = rng.integers(0, count, size=2)
        manual = cosine_sim(vectors[i], vectors[j])
        lib = float(sklearn_cosine_similarity(vectors[i : i + 1], vectors[j : j + 1])[0, 0])
        diff = abs(manual - lib)
        if diff > max_diff:
            max_diff = diff
    assert max_diff <= 1e-6, f"cosine_sim diff {max_diff} exceeds 1e-6"
    return max_diff


def build_and_save_store() -> dict:
    """Embed section chunks (384-dim) and persist as plain files in data/processed/."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    chunks = chunk_by_section()
    assert len(chunks) == 12, f"Expected 12 policy sections, got {len(chunks)}"
    vectors = embed_texts([c["text"] for c in chunks])
    assert vectors.shape == (12, 384)

    STORE_META_PATH.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    np.save(STORE_VECS_PATH, vectors)
    return {"chunks": chunks, "vectors": vectors}


def load_store() -> dict:
    """Load the persisted plain-file policy store, building it if missing."""
    if not STORE_META_PATH.exists() or not STORE_VECS_PATH.exists():
        return build_and_save_store()
    chunks = json.loads(STORE_META_PATH.read_text(encoding="utf-8"))
    vectors = np.load(STORE_VECS_PATH)
    assert vectors.shape[1] == 384
    return {"chunks": chunks, "vectors": vectors}


def retrieve(query: str, k: int = 3, store: dict | None = None) -> list[dict]:
    """Retrieve the top-k chunks scored by manual cosine similarity (descending)."""
    active = store if store is not None else load_store()
    q_vec = embed_texts([query])[0]
    scored = []
    for chunk, vec in zip(active["chunks"], active["vectors"]):
        score = cosine_sim(q_vec, vec)
        scored.append({
            "id": chunk["id"],
            "text": chunk["text"],
            "score": float(score),
        })
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


def _keyword_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in STOP_WORDS}


def retrieve_keyword(query: str, chunks: list[dict], k: int = 3) -> list[dict]:
    """Baseline keyword retriever counting overlapping non-stop-word tokens."""
    q_toks = _keyword_tokens(query)
    scored = []
    for chunk in chunks:
        c_toks = _keyword_tokens(chunk["text"])
        overlap = len(q_toks & c_toks)
        scored.append({
            "id": chunk["id"],
            "text": chunk["text"],
            "score": float(overlap),
        })
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


def fixed_chunk_matches_policy(fixed_chunk_text: str, target_body: str) -> bool:
    """Return True if a fixed-size chunk overlaps meaningfully with the target policy body."""
    c_norm = " ".join(fixed_chunk_text.split())
    b_norm = " ".join(target_body.split())
    # Check 25-char sliding overlap so a tiny boundary word isn't falsely credited
    if len(b_norm) < 25:
        return b_norm in c_norm
    for start in range(0, len(c_norm) - 24, 5):
        if c_norm[start : start + 25] in b_norm:
            return True
    return False
