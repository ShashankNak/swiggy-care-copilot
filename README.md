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
```

*(Steps for Parts B through F will be added here as each part is completed.)*

## Repository layout

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── app.py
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
└── docs/                     # Written Markdown reports and logs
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
