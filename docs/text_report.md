# Ticket Text Classification Report (Part C)

All metrics below come directly from running `python -m src.text` on `data/raw/tickets.csv` (900 tickets, stratified 80/20 split, `random_state=42`).

## 1. Text Cleaning & Preprocessing

`clean_text(s)` runs in order: lowercase → regex remove URLs, order refs (`order #ORD000123`), `@mentions`, `#hashtags` → remove punctuation and digits → tokenize. Verified zero remaining forbidden patterns across all **900 tickets**.

### Five Sample Tickets (Original vs. Cleaned)

| original | cleaned |
| --- | --- |
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

### Stemming vs. Lemmatization

We chose **stemming** (a lightweight deterministic suffix stemmer) in `preprocess(s)` after English stop-word removal. It runs offline with zero external corpus download and collapses inflectional variants quickly, which fits high-throughput ticket routing where exact dictionary grammar matters less than matching shared word roots.

Three words from this corpus where stemming differs from lemmatization:
1. `delivery` / `delivered` → stemmer outputs `delivery` / `deliver`, whereas lemmatization keeps the noun `delivery` and maps `delivered` cleanly to verb `deliver`.
2. `cancellation` → stemmer outputs `cancellat` / `cancelling` → `cancell`, whereas lemmatization keeps the full valid words `cancellation` and `cancel`.
3. `received` → stemmer outputs `receiv`, whereas lemmatization restores the dictionary base form `receive`.

## 2. Bag of Words, TF-IDF & Manual Calculation

| Representation | Shape | Vocabulary Size | Zero Cells (%) |
| --- | --- | --- | --- |
| Bag of Words (`CountVectorizer`) | `900 x 174` | 174 | 96.21% |
| TF-IDF (`TfidfVectorizer`) | `900 x 174` | 174 | 96.21% |

### Step-by-Step `tfidf_manual` Check

- **Ticket:** `T0545` (index `0`): `"I was promised a refund but nothing has come back to my account, very disappointed!!!"`
- **Preprocessed tokens (5 terms):** `['promis', 'refund', 'come', 'account', 'disappoint']`
- **Target term:** `"refund"`
- **Term frequency:** `tf = 1 / 5 = 0.200000`
- **Document frequency:** `df = 129` of `900` documents
- **Inverse document frequency:** `idf = ln(900 / 129) = 1.942582`
- **Product (`tf * idf`):** `0.200000 * 1.942582 = 0.388516`
- **`tfidf_manual` return value:** **`0.388516`** (matches to 6+ decimals)

#### Top 5 Terms in `T0545` by `tfidf_manual`

| term | tfidf_score |
| --- | --- |
| come | 0.716704 |
| promis | 0.562682 |
| account | 0.522548 |
| disappoint | 0.507943 |
| refund | 0.388516 |

## 3. Class Balance

| category | count |
| --- | --- |
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

## 4. Classifier 1: TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`)

Vectorizer fitted on training tickets only (720 train / 180 test, 30 per class).

- **Test Macro-F1:** **`0.9500`**

| category | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9032 | 0.9333 | 0.9180 | 30 |
| food_quality | 1.0000 | 0.9333 | 0.9655 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30 |
| refund_status | 1.0000 | 0.9000 | 0.9474 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |

### Confusion Matrix (6 x 6, rows sum to 30)

| Actual \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| **app_or_account** | 28 | 0 | 1 | 1 | 0 | 0 |
| **food_quality** | 1 | 28 | 0 | 0 | 0 | 1 |
| **late_delivery** | 1 | 0 | 29 | 0 | 0 | 0 |
| **payment_failure** | 0 | 0 | 0 | 30 | 0 | 0 |
| **refund_status** | 1 | 0 | 0 | 1 | 27 | 1 |
| **wrong_or_missing_item** | 0 | 0 | 1 | 0 | 0 | 29 |

## 5. Classifier 2: `all-MiniLM-L6-v2` (384-dim) + PyTorch MLP (`models/ticket_mlp_v1.pt`)

- **Embedding assertion:** `assert embs.shape == (900, 384)` passed on lightly cleaned (unstemmed) tickets.
- **Architecture:** `Linear(384, 128) → ReLU → Dropout(0.3) → Linear(128, 6)`
- **Loss & optimizer:** `nn.CrossEntropyLoss()` on raw logits, `Adam(lr=1e-3, weight_decay=1e-4)` for **120 epochs** (explicit 5-step loop).
- **Regularization:** `Dropout(0.3)` plus `weight_decay=1e-4` to prevent overfitting the 720 training tickets in 384 dimensions.
- **Train Macro-F1:** `0.9667` | **Test Macro-F1:** **`0.9667`**

### Training Loss (every 10 epochs)

| epoch | train_loss |
| --- | --- |
| 10.0000 | 1.6916 |
| 20.0000 | 1.5242 |
| 30.0000 | 1.3018 |
| 40.0000 | 1.0498 |
| 50.0000 | 0.7937 |
| 60.0000 | 0.5861 |
| 70.0000 | 0.4283 |
| 80.0000 | 0.3355 |
| 90.0000 | 0.2653 |
| 100.0000 | 0.2189 |
| 110.0000 | 0.1934 |
| 120.0000 | 0.1671 |

### Per-Class Test Metrics

| category | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9091 | 1.0000 | 0.9524 | 30 |
| food_quality | 1.0000 | 0.9333 | 0.9655 | 30 |
| late_delivery | 1.0000 | 0.9333 | 0.9655 | 30 |
| payment_failure | 1.0000 | 1.0000 | 1.0000 | 30 |
| refund_status | 0.9333 | 0.9333 | 0.9333 | 30 |
| wrong_or_missing_item | 0.9677 | 1.0000 | 0.9836 | 30 |

### Confusion Matrix (6 x 6, rows sum to 30)

| Actual \ Pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| **app_or_account** | 30 | 0 | 0 | 0 | 0 | 0 |
| **food_quality** | 1 | 28 | 0 | 0 | 1 | 0 |
| **late_delivery** | 1 | 0 | 28 | 0 | 1 | 0 |
| **payment_failure** | 0 | 0 | 0 | 30 | 0 | 0 |
| **refund_status** | 1 | 0 | 0 | 0 | 28 | 1 |
| **wrong_or_missing_item** | 0 | 0 | 0 | 0 | 0 | 30 |

**Overfitting note:** Training loss drops steadily from 1.6916 at epoch 10 down to 0.1671 at epoch 120, showing clean convergence on the 720 training embeddings. Because train macro-F1 (`0.9667`) and test macro-F1 (`0.9667`) match, there is no train-vs-test overfitting gap thanks to `Dropout(0.3)` and `weight_decay=1e-4`.

## 6. Classifier Comparison & Error Analysis

### Side-by-Side F1 Comparison

| category | tfidf_logreg_f1 | minilm_mlp_f1 |
| --- | --- | --- |
| app_or_account | 0.9180 | 0.9524 |
| food_quality | 0.9655 | 0.9655 |
| late_delivery | 0.9508 | 0.9655 |
| payment_failure | 0.9677 | 1.0000 |
| refund_status | 0.9474 | 0.9333 |
| wrong_or_missing_item | 0.9508 | 0.9836 |
| MACRO AVG | 0.9500 | 0.9667 |

### Misclassified Test Tickets (6 distinct examples; starting with better classifier: MiniLM + PyTorch MLP)

| ticket_id | classifier | ticket_text | true_category | predicted_category | likely_cause |
| --- | --- | --- | --- | --- | --- |
| T0661 | MiniLM + PyTorch MLP | food quality was terrible, soggy and undercooked, also unable to update my delivery address in the application, kindly resolve | food_quality | app_or_account | Second distracting complaint clause (cross-category phrase) overlaps with the predicted queue. |
| T0010 | MiniLM + PyTorch MLP | My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665 | late_delivery | refund_status | Second distracting complaint clause (cross-category phrase) overlaps with the predicted queue. |
| T0596 | MiniLM + PyTorch MLP | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | Second distracting complaint clause (cross-category phrase) overlaps with the predicted queue. |
| T0514 | MiniLM + PyTorch MLP | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | Second distracting complaint clause (cross-category phrase) overlaps with the predicted queue. |
| T0646 | MiniLM + PyTorch MLP | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | Second distracting complaint clause (cross-category phrase) overlaps with the predicted queue. |
| T0091 | MiniLM + PyTorch MLP | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | Second distracting complaint clause (cross-category phrase) overlaps with the predicted queue. |

**Chosen routing classifier for Parts E and F:** **TF-IDF + Logistic Regression** (`models/ticket_tfidf_v1.pkl`, macro-F1 = **0.9500**). It is fast, lightweight on CPU, requires zero embedding-model call at triage time, and directly matches the sparse keyword signal of support tickets. *Limitation:* Both classifiers were compared on the same 180-ticket test split to pick the routing model as explicitly permitted by the brief.
