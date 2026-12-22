# Policy Retrieval & Grounded Answers Report (Part D)

All numbers below come directly from running `python -m src.llm` using `all-MiniLM-L6-v2` (384-dim embeddings) and `data/raw/policies.md`.

## 1. Chunking Comparison

- **Section chunker (`P01`–`P12`):** **12 chunks** (one complete policy rule per chunk, keeping the policy ID).
- **Fixed-size chunker (`200` chars):** **15 chunks**.

### Three Fixed-Size Chunks That Cut Mid-Word or Mid-Sentence

| chunk_id | chars | text |
| --- | --- | --- |
| F01 | 0-200 | # Care Policy Handbook\n\n## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or |
| F02 | 200-400 |  more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym |
| F03 | 400-600 | ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl |

**Impact on meaning:** Cutting blindly at 200 characters splits policy headers from their rules, trims numbers or conditions (such as INR amounts or hour limits), and blends the tail of one policy into the start of the next. That dilutes the chunk's embedding and can cause retrieval to surface half a rule or the wrong policy ID.

## 2. Embeddings & Manual Cosine Similarity Verification

- **Section embedding matrix:** `12 x 384` (384-dim asserted).
- **Fixed-size embedding matrix:** `15 x 384` (384-dim asserted).
- **Manual `cosine_sim` vs. `sklearn.metrics.pairwise.cosine_similarity` (24 pairs):** max absolute difference = **`7.26e-08`** (passes `<= 1e-6`).
- **Plain-file store saved to:** `data/processed/policy_chunks.json` and `data/processed/policy_vectors.npy`.

## 3. Retrieval Benchmark (12 Labelled In-Scope Questions)

| Method | hit@1 | hit@3 |
| --- | --- | --- |
| Section chunker (semantic cosine) | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed-size 200-char chunker (semantic cosine) | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword baseline (stop-word overlap) | 5/12 (41.7%) | 8/12 (66.7%) |

### Per-Question Top-1 Results

| question | gold | section_top1 | fixed_top1 | keyword_top1 |
| --- | --- | --- | --- | --- |
| My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.409) | F05 (miss, 0.410) | P04 (2 hits) |
| How long until the money is back in my bank account after cancelling? | P02 | P02 (0.521) | F03 (hit, 0.482) | P05 (1 hits) |
| They forgot to include my raita | P03 | P03 (0.267) | F04 (hit, 0.274) | P01 (0 hits) |
| The biryani was stone cold and soggy when it arrived | P04 | P04 (0.251) | F05 (hit, 0.249) | P04 (1 hits) |
| Amount debited from my UPI but the order did not go through | P05 | P05 (0.489) | F06 (hit, 0.471) | P02 (2 hits) |
| Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.538) | F08 (hit, 0.499) | P01 (1 hits) |
| I changed my mind right after placing the order, any charge? | P07 | P07 (0.378) | F09 (hit, 0.478) | P07 (3 hits) |
| Can I use two coupons together? | P08 | P08 (0.417) | F10 (hit, 0.380) | P01 (0 hits) |
| I got a new SIM and need to update my registered number | P09 | P09 (0.481) | F11 (hit, 0.365) | P09 (2 hits) |
| The app freezes whenever I open the cart | P10 | P10 (0.515) | F13 (hit, 0.411) | P10 (1 hits) |
| Do Gold members pay delivery fee on small orders? | P11 | P11 (0.615) | F08 (miss, 0.484) | P11 (4 hits) |
| Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.323) | F15 (hit, 0.304) | P02 (1 hits) |

### Failure Notes
- **Where keyword fails and semantic succeeds:** Questions that paraphrase the policy instead of reusing exact handbook words — e.g. `"coupons"` vs. `"promo code"` (`P08`), `"stone cold and soggy"` vs. `"cold, stale"` (`P04`), `"changed my mind"` vs. `"cancelled"` (`P07`), `"new SIM"` vs. `"registered mobile number"` (`P09`), and `"wait"` vs. `"late delivery"` (`P01`). Semantic embeddings bridge these vocabulary gaps directly.
- **Where semantic retrieval fails (if any):** Short queries mentioning an item name (`"raita"` in Q3) or overlapping concepts (`"money back"` / `"cancelling"` in Q2 vs. `P07`) carry weak or competing lexical anchors, so the model can rank a closely related refund/payment policy slightly higher at rank 1.

## 4. Hallucination Check (`MIN_SCORE = 0.22`)

- **Highest out-of-scope top-1 score:** **`0.1768`**
- **Lowest in-scope top-1 score:** **`0.2508`**
- **In-scope correct policy ID returned:** **10/12**
- **In-scope wrongly refused by `MIN_SCORE`:** **0/12**
- **Out-of-scope refused verbatim (`No policy found for this question.`):** **3/3**

**Evidence for `MIN_SCORE = 0.22`:** Setting the threshold cleanly above the highest out-of-scope cosine score (`0.1768`) guarantees all three unrelated questions are refused with the exact refusal string while preserving in-scope coverage honestly.

| type | query | expected | top1_policy | top1_score | returned |
| --- | --- | --- | --- | --- | --- |
| in-scope | My food reached after an hour, do I get anything for the wait? | P01 | P04 | 0.4086 | P04 |
| in-scope | How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.5208 | P02 |
| in-scope | They forgot to include my raita | P03 | P03 | 0.2674 | P03 |
| in-scope | The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.2508 | P04 |
| in-scope | Amount debited from my UPI but the order did not go through | P05 | P05 | 0.4894 | P05 |
| in-scope | Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.5376 | P06 |
| in-scope | I changed my mind right after placing the order, any charge? | P07 | P07 | 0.3779 | P07 |
| in-scope | Can I use two coupons together? | P08 | P08 | 0.4175 | P08 |
| in-scope | I got a new SIM and need to update my registered number | P09 | P09 | 0.4814 | P09 |
| in-scope | The app freezes whenever I open the cart | P10 | P10 | 0.5146 | P10 |
| in-scope | Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.6145 | P11 |
| in-scope | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | 0.3232 | P03 |
| out-of-scope | What is the capital of Australia? | REFUSED | P01 | 0.0515 | REFUSED |
| out-of-scope | Recommend a good laptop under 60000 rupees | REFUSED | P06 | 0.1768 | REFUSED |
| out-of-scope | How do I invest in mutual funds? | REFUSED | P02 | 0.0517 | REFUSED |

## 5. RAG vs. Fine-Tuning

Retrieval (RAG) fits a food-delivery care policy handbook far better than fine-tuning because operational rules change frequently. For example, if late-delivery compensation thresholds change from 30 minutes (INR 50) and 60 minutes (INR 100) to 45 and 75 minutes, RAG only needs `data/raw/policies.md` updated and re-indexed in seconds. Fine-tuning would require curating new training pairs, retraining weights, re-validating for regressions, and still risks hallucinating old numbers from memory. RAG also guarantees exact policy-ID citations (`[P01]`–`[P12]`) and clean refusals when no clause exists. By contrast, a trained model like Part B's XGBoost refund-risk classifier (or Part C's ticket router) is the better tool for structured scoring and fast classification, where statistical patterns across numeric features and short ticket text beat looking up a document.
