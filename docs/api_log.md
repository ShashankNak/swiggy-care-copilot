# API Request Log & Batch vs. Real-Time Benchmark (Part F)

## Server Start Command

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Calls below were executed locally against the FastAPI application (`app:app`) using `fastapi.testclient.TestClient` (full ASGI + Pydantic validation, localhost only).

## 1. Health Check

#### GET /health — HTTP `200` (`144.87 ms`)

**Response:**
```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.2
}
```


## 2. `POST /predict-risk` (3 Calls, incl. 1 Invalid Rejection)

#### Call 1 — Valid high-risk late order (ORD000266) — HTTP `200` (`18.55 ms`)

**Request:**
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```
**Response:**
```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.756154,
  "threshold": 0.2,
  "is_high_risk": true
}
```

#### Call 2 — Valid normal order (ORD000002) — HTTP `200` (`14.27 ms`)

**Request:**
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```
**Response:**
```json
{
  "order_id": "ORD000002",
  "risk_probability": 0.069732,
  "threshold": 0.2,
  "is_high_risk": false
}
```

#### Call 3 — Invalid malformed order_id (ORD00026) — HTTP `422` (`5.19 ms`)

**Request:**
```json
{
  "order_id": "ORD00026",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "string_pattern_mismatch",
      "loc": [
        "body",
        "order_id"
      ],
      "msg": "String should match pattern '^ORD\\d{6}$'",
      "input": "ORD00026",
      "ctx": {
        "pattern": "^ORD\\d{6}$"
      }
    }
  ]
}
```


## 3. `POST /triage` (3 Calls, incl. 1 Invalid Rejection)

#### Call 1 — Valid late-delivery ticket — HTTP `200` (`19.03 ms`)

**Request:**
```json
{
  "text": "my order has not arrived and it is late"
}
```
**Response:**
```json
{
  "category": "late_delivery",
  "confidence": 0.512471
}
```

#### Call 2 — Valid payment-failure ticket — HTTP `200` (`4.75 ms`)

**Request:**
```json
{
  "text": "money got debited but order was not confirmed"
}
```
**Response:**
```json
{
  "category": "payment_failure",
  "confidence": 0.778499
}
```

#### Call 3 — Invalid whitespace-only ticket — HTTP `422` (`3.81 ms`)

**Request:**
```json
{
  "text": "   "
}
```
**Response:**
```json
{
  "detail": "Ticket text must not be empty or whitespace."
}
```


## 4. `POST /ask` (3 Calls, incl. 1 Invalid Rejection)

#### Call 1 — Valid order compensation query (ORD000266) — HTTP `200` (`5573.51 ms`)

**Request:**
```json
{
  "message": "ORD000266 was delivered very late, what do I get?",
  "session_id": "demo-1"
}
```
**Response:**
```json
{
  "session_id": "demo-1",
  "answer": "Order ORD000266 (promised 30 min, actual 134 min, delay 104 min) is eligible for INR 100 wallet credit under P01. Refund risk probability is 0.7562 (high risk). [P01]",
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "trace": [
    {
      "thought": "Valid order ID 'ORD000266' identified (category=wrong_or_missing_item). Look up order details first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Check policy P01 late-delivery compensation for order 'ORD000266'.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Score refund risk for order 'ORD000266' using model_v2.pkl.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7561537027359009,
        "threshold": 0.2,
        "is_high_risk": true
      }
    }
  ]
}
```

#### Call 2 — Valid policy question (card refund) — HTTP `200` (`25.63 ms`)

**Request:**
```json
{
  "message": "How long does a card refund take?",
  "session_id": "demo-2"
}
```
**Response:**
```json
{
  "session_id": "demo-2",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "tools_called": [
    "search_policy"
  ],
  "trace": [
    {
      "thought": "No order ID in message (category=refund_status). Search care policy handbook.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": {
        "query": "How long does a card refund take?",
        "results": [
          {
            "id": "P02",
            "text": "P02 - Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
            "score": 0.669778745855147
          },
          {
            "id": "P05",
            "text": "P05 - Failed Payments with Amount Deducted: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "score": 0.3248167494003209
          },
          {
            "id": "P01",
            "text": "P01 - Late Delivery Compensation: When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
            "score": 0.32033602399236144
          }
        ]
      }
    }
  ]
}
```

#### Call 3 — Invalid whitespace-only message — HTTP `422` (`4.37 ms`)

**Request:**
```json
{
  "message": "   ",
  "session_id": "demo-3"
}
```
**Response:**
```json
{
  "detail": "Message must not be empty or whitespace."
}
```


## 5. Batch vs. Real-Time Prediction Benchmark (`src/predict.py`)

Measured on `data/processed/orders_clean.csv` (**4,000 orders**, `model_v2.pkl` = tuned XGBoost).

| Mode | Workload | Total Time (ms) | Per-Order Time (ms) |
| --- | --- | --- | --- |
| Real-time (`predict_one`) | 100 sequential single-order calls | 914.00 | 9.140 |
| Batch (`predict_batch`) | 1 vectorized call over 4,000 orders | 37.79 | 0.0094 |

### Agreement Check (20 orders)
- **In-memory max absolute difference (`predict_batch` vs. `predict_one`):** **`0.00e+00`** (passes `<= 1e-9`)
- **CSV round-trip max absolute difference:** **`0.00e+00`** (passes `<= 1e-6`)

### Which Care Use Cases Fit Each Mode?
Real-time mode (`predict_one` / `POST /predict-risk`) suits interactive moments such as a live customer chat message, an incoming ticket triage screen, or checking a single delayed order as soon as a rider passes the promised ETA. Batch mode (`predict_batch`) is far faster per order because feature encoding, segment lookup, and model scoring happen once in vectorized arrays — making it ideal for nightly risk lists of active orders, weekly operations reporting, or re-scoring the full dataset after retraining a new model version.
