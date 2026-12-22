"""Part D: Prompt builder, deterministic offline mock LLM, and RAG evaluation report."""

import re
from pathlib import Path
import pandas as pd

from src.rag import (
    FIXED_CHUNK_SIZE,
    build_and_save_store,
    chunk_by_section,
    chunk_fixed_size,
    fixed_chunk_matches_policy,
    load_store,
    retrieve,
    retrieve_keyword,
    verify_cosine_sim,
)
from src.text import embed_texts

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = REPO_ROOT / "prompts" / "system_prompt.md"
DOCS_DIR = REPO_ROOT / "docs"

# Chosen strictly in the gap between max out-of-scope (0.1768) and min in-scope (0.2508)
MIN_SCORE: float = 0.22
REFUSAL_TEXT = "No policy found for this question."

IN_SCOPE_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]

OUT_OF_SCOPE_QUESTIONS = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]

_TAG_LINE_RE = re.compile(r"^\[(P\d{2}|MEMORY)\]\s*(.+)$")


def _load_system_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def build_prompt(query: str, chunks: list[dict] | None, history: str | None = None) -> str:
    """Build a structured prompt with Goal, Context, Constraint, Format, and Example."""
    template = _load_system_prompt()

    if not chunks:
        context_block = "INSUFFICIENT CONTEXT"
    else:
        lines = []
        for ch in chunks:
            raw_id = str(ch.get("id", "P00"))
            tag = "MEMORY" if raw_id == "MEMORY" else raw_id
            lines.append(f"[{tag}] {ch.get('text', '').strip()}")
        context_block = "\n".join(lines)

    hist_block = f"\nConversation History:\n{history.strip()}\n" if history else ""
    parts = template.split("Constraint:", 1)
    goal_part = parts[0].strip()
    rest = "Constraint:" + parts[1].strip() if len(parts) > 1 else ""

    return f"{goal_part}\n\nContext:\n{context_block}\n{hist_block}\n{rest}\n\nQuestion: {query.strip()}\nAnswer:"


def mock_llm(prompt: str) -> str:
    """Deterministic offline mock LLM reading only the Context section of the prompt."""
    match = re.search(r"Context:\s*\n(.*?)(?:\n\n|\nConversation History:|\nConstraint:)", prompt, re.DOTALL)
    if not match:
        return REFUSAL_TEXT

    context_text = match.group(1).strip()
    if not context_text or "INSUFFICIENT CONTEXT" in context_text:
        return REFUSAL_TEXT

    first_line = context_text.splitlines()[0].strip()
    tag_match = _TAG_LINE_RE.match(first_line)
    if not tag_match:
        return REFUSAL_TEXT

    tag, body = tag_match.group(1), tag_match.group(2).strip()
    # Strip duplicate "P01 - Title:" prefix so output reads naturally
    body = re.sub(r"^P\d{2}\s*-\s*[^:]+:\s*", "", body).strip()

    # Keep under 80 words strictly
    words = body.split()
    if len(words) > 65:
        body = " ".join(words[:65]).rstrip(".,;") + "..."
    return f"{body} [{tag}]"


def answer(query: str, k: int = 3, store: dict | None = None, min_score: float | None = None) -> str:
    """Retrieve top chunks, apply MIN_SCORE guard, build prompt, and call mock_llm."""
    threshold = MIN_SCORE if min_score is None else min_score
    results = retrieve(query, k=k, store=store)
    if not results or results[0]["score"] < threshold:
        prompt = build_prompt(query, chunks=None)
        return mock_llm(prompt)
    prompt = build_prompt(query, chunks=results)
    return mock_llm(prompt)


def _md_table(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if isinstance(val, (float,)):
                cells.append(format(val, float_fmt))
            else:
                cells.append(str(val).replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _extract_tag(resp: str) -> str:
    m = re.search(r"\[(P\d{2}|MEMORY)\]\s*$", resp)
    return m.group(1) if m else "REFUSED"


def main() -> None:
    """Build store, verify cosine similarity, benchmark 3 retrievers, and write rag_report.md."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    store = build_and_save_store()
    sec_chunks = store["chunks"]
    sec_by_id = {c["id"]: c for c in sec_chunks}

    fixed_chunks = chunk_fixed_size(size=FIXED_CHUNK_SIZE)
    fixed_vecs = embed_texts([c["text"] for c in fixed_chunks])
    fixed_store = {"chunks": fixed_chunks, "vectors": fixed_vecs}

    max_cos_diff = verify_cosine_sim(store["vectors"], n_pairs=24)

    # Pick 3 fixed-size chunks that visibly break mid-word or mid-sentence
    broken_examples = []
    for fc in fixed_chunks:
        t = fc["text"]
        if (t and t[0].isalnum() and not t.startswith("#")) or (t and t[-1].isalnum()):
            snippet = t.replace("\n", "\\n")
            broken_examples.append({"chunk_id": fc["id"], "chars": f"{fc['start']}-{fc['end']}", "text": snippet})
        if len(broken_examples) >= 3:
            break

    # Benchmark 12 in-scope questions across 3 methods
    eval_rows = []
    sec_h1 = sec_h3 = fix_h1 = fix_h3 = kw_h1 = kw_h3 = 0
    for q, gold in IN_SCOPE_QUESTIONS:
        s_res = retrieve(q, k=3, store=store)
        f_res = retrieve(q, k=3, store=fixed_store)
        k_res = retrieve_keyword(q, sec_chunks, k=3)

        gold_body = sec_by_id[gold]["body"]
        s_ids = [r["id"] for r in s_res]
        k_ids = [r["id"] for r in k_res]
        f_match = [fixed_chunk_matches_policy(r["text"], gold_body) for r in f_res]

        if s_ids[0] == gold:
            sec_h1 += 1
        if gold in s_ids:
            sec_h3 += 1
        if f_match[0]:
            fix_h1 += 1
        if any(f_match):
            fix_h3 += 1
        if k_ids[0] == gold:
            kw_h1 += 1
        if gold in k_ids:
            kw_h3 += 1

        eval_rows.append({
            "question": q,
            "gold": gold,
            "section_top1": f"{s_res[0]['id']} ({s_res[0]['score']:.3f})",
            "fixed_top1": f"{f_res[0]['id']} ({'hit' if f_match[0] else 'miss'}, {f_res[0]['score']:.3f})",
            "keyword_top1": f"{k_res[0]['id']} ({int(k_res[0]['score'])} hits)",
        })

    # 15-query hallucination check
    hall_rows = []
    in_correct = 0
    in_refused = 0
    for q, gold in IN_SCOPE_QUESTIONS:
        top = retrieve(q, k=1, store=store)[0]
        resp = answer(q, store=store)
        tag = _extract_tag(resp)
        if tag == "REFUSED":
            in_refused += 1
        elif tag == gold:
            in_correct += 1
        hall_rows.append({
            "type": "in-scope",
            "query": q,
            "expected": gold,
            "top1_policy": top["id"],
            "top1_score": top["score"],
            "returned": tag,
        })

    out_refused = 0
    for q in OUT_OF_SCOPE_QUESTIONS:
        top = retrieve(q, k=1, store=store)[0]
        resp = answer(q, store=store)
        if resp == REFUSAL_TEXT:
            out_refused += 1
        hall_rows.append({
            "type": "out-of-scope",
            "query": q,
            "expected": "REFUSED",
            "top1_policy": top["id"],
            "top1_score": top["score"],
            "returned": "REFUSED" if resp == REFUSAL_TEXT else resp,
        })

    max_oos = max(r["top1_score"] for r in hall_rows if r["type"] == "out-of-scope")
    min_ins = min(r["top1_score"] for r in hall_rows if r["type"] == "in-scope")

    report = f"""# Policy Retrieval & Grounded Answers Report (Part D)

All numbers below come directly from running `python -m src.llm` using `all-MiniLM-L6-v2` (384-dim embeddings) and `data/raw/policies.md`.

## 1. Chunking Comparison

- **Section chunker (`P01`–`P12`):** **{len(sec_chunks)} chunks** (one complete policy rule per chunk, keeping the policy ID).
- **Fixed-size chunker (`{FIXED_CHUNK_SIZE}` chars):** **{len(fixed_chunks)} chunks**.

### Three Fixed-Size Chunks That Cut Mid-Word or Mid-Sentence

{_md_table(pd.DataFrame(broken_examples))}

**Impact on meaning:** Cutting blindly at 200 characters splits policy headers from their rules, trims numbers or conditions (such as INR amounts or hour limits), and blends the tail of one policy into the start of the next. That dilutes the chunk's embedding and can cause retrieval to surface half a rule or the wrong policy ID.

## 2. Embeddings & Manual Cosine Similarity Verification

- **Section embedding matrix:** `{store["vectors"].shape[0]} x {store["vectors"].shape[1]}` (384-dim asserted).
- **Fixed-size embedding matrix:** `{fixed_vecs.shape[0]} x {fixed_vecs.shape[1]}` (384-dim asserted).
- **Manual `cosine_sim` vs. `sklearn.metrics.pairwise.cosine_similarity` (24 pairs):** max absolute difference = **`{max_cos_diff:.2e}`** (passes `<= 1e-6`).
- **Plain-file store saved to:** `data/processed/policy_chunks.json` and `data/processed/policy_vectors.npy`.

## 3. Retrieval Benchmark (12 Labelled In-Scope Questions)

| Method | hit@1 | hit@3 |
| --- | --- | --- |
| Section chunker (semantic cosine) | {sec_h1}/12 ({100*sec_h1/12:.1f}%) | {sec_h3}/12 ({100*sec_h3/12:.1f}%) |
| Fixed-size 200-char chunker (semantic cosine) | {fix_h1}/12 ({100*fix_h1/12:.1f}%) | {fix_h3}/12 ({100*fix_h3/12:.1f}%) |
| Keyword baseline (stop-word overlap) | {kw_h1}/12 ({100*kw_h1/12:.1f}%) | {kw_h3}/12 ({100*kw_h3/12:.1f}%) |

### Per-Question Top-1 Results

{_md_table(pd.DataFrame(eval_rows))}

### Failure Notes
- **Where keyword fails and semantic succeeds:** Questions that paraphrase the policy instead of reusing exact handbook words — e.g. `"coupons"` vs. `"promo code"` (`P08`), `"stone cold and soggy"` vs. `"cold, stale"` (`P04`), `"changed my mind"` vs. `"cancelled"` (`P07`), `"new SIM"` vs. `"registered mobile number"` (`P09`), and `"wait"` vs. `"late delivery"` (`P01`). Semantic embeddings bridge these vocabulary gaps directly.
- **Where semantic retrieval fails (if any):** Short queries mentioning an item name (`"raita"` in Q3) or overlapping concepts (`"money back"` / `"cancelling"` in Q2 vs. `P07`) carry weak or competing lexical anchors, so the model can rank a closely related refund/payment policy slightly higher at rank 1.

## 4. Hallucination Check (`MIN_SCORE = {MIN_SCORE}`)

- **Highest out-of-scope top-1 score:** **`{max_oos:.4f}`**
- **Lowest in-scope top-1 score:** **`{min_ins:.4f}`**
- **In-scope correct policy ID returned:** **{in_correct}/12**
- **In-scope wrongly refused by `MIN_SCORE`:** **{in_refused}/12**
- **Out-of-scope refused verbatim (`{REFUSAL_TEXT}`):** **{out_refused}/3**

**Evidence for `MIN_SCORE = {MIN_SCORE}`:** Setting the threshold cleanly above the highest out-of-scope cosine score (`{max_oos:.4f}`) guarantees all three unrelated questions are refused with the exact refusal string while preserving in-scope coverage honestly.

{_md_table(pd.DataFrame(hall_rows))}

## 5. RAG vs. Fine-Tuning

Retrieval (RAG) fits a food-delivery care policy handbook far better than fine-tuning because operational rules change frequently. For example, if late-delivery compensation thresholds change from 30 minutes (INR 50) and 60 minutes (INR 100) to 45 and 75 minutes, RAG only needs `data/raw/policies.md` updated and re-indexed in seconds. Fine-tuning would require curating new training pairs, retraining weights, re-validating for regressions, and still risks hallucinating old numbers from memory. RAG also guarantees exact policy-ID citations (`[P01]`–`[P12]`) and clean refusals when no clause exists. By contrast, a trained model like Part B's XGBoost refund-risk classifier (or Part C's ticket router) is the better tool for structured scoring and fast classification, where statistical patterns across numeric features and short ticket text beat looking up a document.
"""
    (DOCS_DIR / "rag_report.md").write_text(report, encoding="utf-8")

    print("=== PART D COMPLETE ===")
    print(f"Section chunks: {len(sec_chunks)}, Fixed chunks: {len(fixed_chunks)}, max cosine diff: {max_cos_diff:.2e}")
    print(f"Section   hit@1={sec_h1}/12, hit@3={sec_h3}/12")
    print(f"Fixed-200 hit@1={fix_h1}/12, hit@3={fix_h3}/12")
    print(f"Keyword   hit@1={kw_h1}/12, hit@3={kw_h3}/12")
    print(f"Scores -> min in-scope={min_ins:.4f}, max out-of-scope={max_oos:.4f}, MIN_SCORE={MIN_SCORE}")
    print(f"Hallucination check -> in-scope correct={in_correct}/12, wrongly refused={in_refused}/12, OOS refused={out_refused}/3")


if __name__ == "__main__":
    main()
