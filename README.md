# Swiggy Care Copilot

An end-to-end food-delivery care operations system built in Python using synthetic data. It predicts order refund risk, triages incoming support tickets, retrieves care policy rules accurately, wraps those components into a tool-using assistant with memory, and exposes the system over a local FastAPI service.

## Overview

Care teams deal with three recurring operational problems:
- Spotting orders likely to end in a refund before the customer complains.
- Routing incoming support tickets to the right queue quickly.
- Answering policy questions accurately using the exact policy clause without making up rules.

This repository solves all three in six connected parts (`A` to `F`), where every later part imports and builds on the code, data, and models from earlier parts:

- **Part A:** Repository setup, synthetic data audit, cleaning, and feature engineering.
- **Part B:** Customer segmentation and refund-risk modeling with cost-based thresholding and fairness checks.
- **Part C:** Support ticket text cleaning, TF-IDF + Logistic Regression baseline, and sentence-embedding PyTorch classifier.
- **Part D:** Policy handbook chunking, semantic retrieval, and grounded Q&A using a deterministic local mock LLM.
- **Part E:** Care agent with tool calling, input validation, and multi-turn memory.
- **Part F:** Local FastAPI server, batch vs. real-time benchmark, model card, and Responsible AI checklist.

All data is **synthetic** and generated locally with a fixed seed (`SEED = 2604`). No real customer data, paid APIs, or cloud services are used.

## Setup

Create a fresh virtual environment and install pinned dependencies:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> On macOS, run `brew install libomp` before installing/using `xgboost`.

## How to reproduce

Run all commands from the repository root in order:

```bash
# 1. Generate raw synthetic datasets (orders.csv, tickets.csv, policies.md)
python src/generate_data.py

# 2. Part A - Data audit, cleaning, EDA, and feature engineering
python -m src.data
python -m src.features

# 3. Part B - Customer segmentation, training, tuning, fairness, and registry
python -m src.segments
python -m src.train

# 4. Part C - Ticket text cleaning, manual TF-IDF, and both classifiers
python -m src.text

# 5. Part D - Policy chunking, embedding store, retrieval benchmark, and RAG report
python -m src.llm

# 6. Part E - Care agent refusals, 12-turn scripted session, and 8 scenarios
python -m src.agent

# 7. Part F - Start the local FastAPI server (localhost only)
uvicorn app:app --host 127.0.0.1 --port 8000
```

## Repository layout

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── app.py                    # Part F: FastAPI service (localhost)
├── data/
│   ├── raw/                  # Synthetic inputs (never edited after generation)
│   └── processed/            # Cleaned data, features, segments, and policy store
├── notebooks/                # Optional exploration notebooks
├── src/
│   ├── __init__.py
│   ├── generate_data.py      # Fixed-seed synthetic data generator
│   ├── data.py               # Part A: loading, auditing, and cleaning
│   ├── features.py           # Part A: feature engineering
│   ├── segments.py           # Part B: K-Means customer segmentation
│   ├── train.py              # Part B: training, CV, tuning, fairness
│   ├── predict.py            # Parts B & F: single & batch inference
│   ├── text.py               # Part C: text cleaning and ticket classifiers
│   ├── rag.py                # Part D: chunking, embeddings, retrieval
│   ├── llm.py                # Part D: prompt builder and deterministic mock LLM
│   ├── tools.py              # Part E: agent tool functions
│   ├── memory.py             # Part E: conversation buffer, key facts, vector recall
│   └── agent.py              # Part E: tool-using care agent loop
├── models/                   # Serialized models and model_registry.md
├── prompts/
│   └── system_prompt.md      # Part D: static prompt template
└── docs/
    ├── data_audit.md         # Part A
    ├── eda_findings.md       # Part A
    ├── modelling_report.md   # Part B
    ├── text_report.md        # Part C
    ├── rag_report.md         # Part D
    ├── agent_report.md       # Part E
    └── api_log.md            # Part F
```

## Versions used

| Component | Version |
|---|---|
| Python | 3.13.7 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scikit-learn | 1.10.0 |
| xgboost | 3.5.0 |
| joblib | 1.6.0 |
| torch (CPU) | 2.16.0 |
| sentence-transformers | 6.3.0 |
| fastapi | 0.168.4 |
| uvicorn | 0.58.0 |
| pydantic | 2.14.4 |
| httpx | 0.29.0 |

## Results summary

All numbers below are copied directly from the corresponding reports in `docs/`.

| Part | Component / Metric | Result | Source |
| --- | --- | --- | --- |
| **Part B** | Champion refund-risk model (`model_v2.pkl`) | Tuned XGBoost (`CV ROC AUC = 0.7694`, `Test ROC AUC = 0.7896`, `Test Precision = 0.9474`, `Test Recall = 0.2118`, `Test F1 = 0.3462` at `0.50`; `RISK_THRESHOLD = 0.2`, cost `INR 6,420`) | `docs/modelling_report.md` |
| **Part C** | Classifier 1: TF-IDF + Logistic Regression | Test Macro-F1 = **`0.9500`** (chosen router for fast CPU inference) | `docs/text_report.md` |
| **Part C** | Classifier 2: `all-MiniLM-L6-v2` + PyTorch MLP | Test Macro-F1 = **`0.9667`** (Train Macro-F1 = `0.9667`) | `docs/text_report.md` |
| **Part D** | Section chunker (semantic cosine) | `hit@1 = 10/12 (83.3%)`, `hit@3 = 11/12 (91.7%)` | `docs/rag_report.md` |
| **Part D** | Fixed-size 200-char chunker (semantic cosine) | `hit@1 = 10/12 (83.3%)`, `hit@3 = 11/12 (91.7%)` | `docs/rag_report.md` |
| **Part D** | Keyword baseline (stop-word overlap) | `hit@1 = 5/12 (41.7%)`, `hit@3 = 8/12 (66.7%)` | `docs/rag_report.md` |
| **Part D** | Hallucination check (`MIN_SCORE = 0.22`) | In-scope correct: `10/12`, wrongly refused: `0/12`, out-of-scope refused: `3/3` | `docs/rag_report.md` |

## Model card

- **Intended use:** Internal food-delivery care operations support — proactively flagging orders with elevated refund risk, routing support tickets into 6 queues, and answering policy questions with exact handbook citations (`P01`–`P12`).
- **Data:** Entirely **synthetic** data generated by `src/generate_data.py` (`SEED = 2604`): 4,000 unique orders (1,048 customers, 10.675% refund rate), 900 tickets (150 per category), and 12 care policies. No real Swiggy or customer data is used.
- **Metrics:** Active refund-risk champion `models/model_v2.pkl` (tuned XGBoost) achieved CV ROC AUC `0.7694` and test ROC AUC `0.7896`. At the cost-optimal threshold `RISK_THRESHOLD = 0.2` (FP = INR 15, FN = INR 120), test precision is `0.3704`, recall is `0.4706`, F1 is `0.4145`, and total test cost is `INR 6,420`.
- **Fairness findings (`Metro` vs. `Tier-2` at `RISK_THRESHOLD = 0.2`):**
  - `Metro` (`n = 634`, `67` positives): predicted risky rate `0.1183`, recall `0.4478`, precision `0.4000`.
  - `Tier-2` (`n = 166`, `18` positives): predicted risky rate `0.1988`, recall `0.5556`, precision `0.3030`.
  - Absolute gaps: demographic parity `0.0805`, recall `0.1078`, precision `0.0970` (indicative only due to the small `Tier-2` positive count of 18 orders).
- **Known limitations:**
  - Synthetic data simplifies real-world restaurant, rider, and fraud patterns.
  - Cleaning imputation medians (Part A) and K-Means segmentation (Part B) are computed on all rows before splitting (documented simplification).
  - The cost threshold (`RISK_THRESHOLD = 0.2`) was selected using the test-set cost table, so reported cost is slightly optimistic compared with out-of-fold threshold tuning.
  - `mock_llm` is a deterministic offline template parser, not a generative language model.
- **Human-oversight rule:** Following policy `P12`, any order flagged as high refund risk (`probability >= 0.2`) must be **reviewed by a human care executive before any automatic rejection or punitive action** is taken.

## Monitoring and retraining

| Signal | Baseline | Retraining Trigger |
| --- | --- | --- |
| **Order refund rate** | `10.675%` overall | Rolling 14-day refund rate shifts by more than **±2.5 percentage points** (above `13.2%` or below `8.2%`). |
| **Delivery delay distribution** | Median `delay_min` ≈ `13 min` | 90th-percentile delay increases by **> 10 minutes** or Population Stability Index (PSI) on `delay_min` exceeds **0.20**. |
| **Ticket category mix** | Balanced `16.7%` per class (synthetic) | Any category's weekly share shifts by **> 10 percentage points** or low-confidence triage tickets (`confidence < 0.45`) exceed **15%** of volume. |
| **Model ranking drift** | CV ROC AUC `0.7694` | Live 30-day ROC AUC drops below **`0.72`** or recall at `RISK_THRESHOLD = 0.2` falls below **`0.40`**. |

## Versioning

- **Track in Git:** Source code (`src/*.py`, `app.py`), `requirements.txt`, `README.md`, `LICENSE`, `prompts/system_prompt.md`, `models/model_registry.md`, and Markdown reports (`docs/*.md`).
- **Track in DVC (data & model versioning) in production:** Raw and processed datasets (`data/raw/*.csv`, `data/processed/*`), serialized models (`models/*.pkl`, `models/*.pt`), and policy embedding arrays (`policy_vectors.npy`). They are committed directly here only because this capstone is small and synthetic.
- **Why code alone cannot reproduce a model:** A trained model is a function of both **code and data**. If `orders.csv` changes (new cities, updated delay patterns, or different label rates), running the exact same `src/train.py` commit produces different trees, scalers, thresholds, and metrics.

## Responsible AI checklist

| # | Criterion | Status | Evidence / Reason |
| --- | --- | --- | --- |
| 1 | Data representativeness | **not met** | Synthetic dataset (`src/generate_data.py`) mimics food-delivery care structure but lacks real Swiggy traffic, seasonal spikes, and full regional diversity. |
| 2 | Missing data and outliers handled | **met** | `src/data.py` (`clean_orders`) and `docs/data_audit.md` document exact deduplication, median imputation, and IQR flagging (`is_high_value_order`) without dropping outliers. |
| 3 | Bias evaluated on all groups | **met** | `docs/modelling_report.md` Section 8 evaluates demographic parity, recall, and precision gaps between `Metro` and `Tier-2` orders and notes the small `Tier-2` sample limitation. |
| 4 | Stability under cross-validation | **met** | `src/train.py` and `docs/modelling_report.md` Section 4–5 report 5-fold stratified CV mean/std ROC AUC and overfitting gaps for all three models. |
| 5 | Explainability | **met** | `docs/modelling_report.md` Section 7 provides L1/L2 feature elimination plus top-10 impurity and permutation importance; `src/rag.py` and `src/agent.py` return exact `[Pxx]`/`[MEMORY]` citations and full `thought/action/observation` traces. |
| 6 | Privacy | **met** | Synthetic data only (`SEED = 2604`); zero real customer PII, secrets, or API keys in the repository (`.gitignore` excludes `.env`). |
| 7 | Human oversight for high-risk decisions | **met** | Policy `P12` (`data/raw/policies.md`) and the Model card above require human review before any automatic rejection of a high-risk order. |
| 8 | Continuous monitoring | **met** | Defined above under *Monitoring and retraining* with four concrete operational and model signals plus quantitative retraining triggers. |
