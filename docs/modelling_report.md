# Modelling Report — Customer Segments & Refund-Risk Prediction

All numbers below come directly from running `python -m src.train` on `data/processed/orders_clean.csv` and `data/processed/orders_features.csv` (`random_state=42`).

## 1. Customer Segmentation (`src/segments.py`)

Aggregated to **1,048 unique customers** using `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days` (standardized before K-Means).

### K = 2 to 6 Evaluation

| k | inertia | silhouette |
| --- | --- | --- |
| 2.0000 | 1473.6338 | 0.5337 |
| 3.0000 | 465.9061 | 0.7000 |
| 4.0000 | 362.4480 | 0.5825 |
| 5.0000 | 305.2331 | 0.5777 |
| 6.0000 | 260.3505 | 0.4919 |

**Chosen K = 3:** Moving from K=2 to K=3 produces a sharp drop in inertia while achieving the highest silhouette score across the tested range. Adding K=4 or more clusters reduces inertia much more slowly and lowers silhouette separation, which indicates over-splitting the three natural customer groups.

### Segment Profile Table (K = 3)

| segment | segment_name | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | orders | refund_rate_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | New / Low-Frequency | 366 | 2.22 | 325.95 | 60.99 | 675 | 11.41 |
| 1 | Frequent Loyalists | 412 | 14.00 | 278.58 | 704.57 | 2605 | 9.90 |
| 2 | Premium Occasional | 270 | 5.12 | 740.00 | 510.99 | 720 | 12.78 |

## 2. Stratified Train / Test Split

- **Train (80%):** 3,200 orders — `refund_requested = 0`: 2,858, `refund_requested = 1`: 342 (10.688%)
- **Test (20%):** 800 orders — `refund_requested = 0`: 715, `refund_requested = 1`: 85 (10.625%)

## 3. Always-"No Refund" Baseline & Logistic Regression

- **Always-"no refund" test accuracy:** **0.8938** (89.38%)
- **Why accuracy misleads here:** Roughly 89.3% of orders do not ask for a refund, so a trivial model that ignores every feature still looks almost 90% accurate. However, it catches zero actual refunds (0% recall), which defeats the entire purpose of proactive care outreach.

### Logistic Regression Test Confusion Matrix (threshold = 0.50)

| Actual \ Predicted | No Refund (0) | Refund (1) |
| --- | --- | --- |
| **No Refund (0)** | 713 | 2 |
| **Refund (1)** | 67 | 18 |

## 4. Baseline Model Comparison & 5-Fold Stratified CV

| model | test_precision | test_recall | test_f1 | test_roc_auc | train_roc_auc | cv_roc_auc_mean | cv_roc_auc_std | train_minus_cv |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.9000 | 0.2118 | 0.3429 | 0.7919 | 0.7889 | 0.7646 | 0.0265 | 0.0244 |
| Random Forest | 0.9412 | 0.1882 | 0.3137 | 0.7383 | 1.0000 | 0.7343 | 0.0187 | 0.2657 |
| XGBoost | 0.7619 | 0.1882 | 0.3019 | 0.6987 | 1.0000 | 0.7092 | 0.0179 | 0.2908 |

- **Overfitting check (train ROC AUC minus CV ROC AUC):**
  - **Logistic Regression:** gap = 0.0244 (minimal gap — well-regularized, no overfitting).
  - **Random Forest (untuned):** gap = 0.2657 (large gap — memorizing training rows despite solid CV score).
  - **XGBoost (untuned):** gap = 0.2908 (large gap — deep default boosting overfits training data).

Best untuned baseline saved as `models/model_v1.pkl`: **Logistic Regression**.

## 5. Hyperparameter Tuning (5-Fold Stratified CV on Train)

**Chosen CV scoring metric:** `roc_auc`. With only 10.675% positive orders, accuracy is uninformative and threshold-dependent F1 can fluctuate heavily across probability calibration changes. `roc_auc` evaluates ranking quality across all thresholds cleanly.

| Model | Search Strategy | Combinations Evaluated | Best CV ROC AUC | Best Params | Test Precision | Test Recall | Test F1 | Test ROC AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | `GridSearchCV` | 27 | 0.7633 | `{'max_depth': 4, 'min_samples_leaf': 10, 'n_estimators': 300}` | 1.0000 | 0.1765 | 0.3000 | 0.7836 |
| XGBoost | `RandomizedSearchCV` (`n_iter=15`) | 15 | 0.7694 | `{'subsample': 0.7, 'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.02, 'colsample_bytree': 1.0}` | 0.9474 | 0.2118 | 0.3462 | 0.7896 |

**Champion selected by CV ROC AUC (not test score):** **XGBoost (tuned)** (CV ROC AUC = **0.7694**), saved as `models/model_v2.pkl`.

## 6. Cost-Based Decision Threshold

Cost model: **False Positive = INR 15** (proactive check on a safe order), **False Negative = INR 120** (unprevented refund).

| threshold | tn | fp | fn | tp | precision | recall | f1 | total_cost_inr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2000 | 647.0000 | 68.0000 | 45.0000 | 40.0000 | 0.3704 | 0.4706 | 0.4145 | 6420.0000 |
| 0.3000 | 693.0000 | 22.0000 | 56.0000 | 29.0000 | 0.5686 | 0.3412 | 0.4265 | 7050.0000 |
| 0.4000 | 707.0000 | 8.0000 | 63.0000 | 22.0000 | 0.7333 | 0.2588 | 0.3826 | 7680.0000 |
| 0.5000 | 714.0000 | 1.0000 | 67.0000 | 18.0000 | 0.9474 | 0.2118 | 0.3462 | 8055.0000 |

**Selected `RISK_THRESHOLD`:** **`0.2`** (lowest total test-set cost = **INR 6,420**).

*Limitation:* This threshold is evaluated and chosen on the test-set cost table as permitted by the brief, which means test-set cost is slightly optimistic compared with selecting the threshold on an out-of-fold validation set.

## 7. Regularization (L2 vs. L1) & Feature Importance

- **L2 Logistic Regression (`l1_ratio=0.0`, `alpha=5.0`, equivalent to `C=0.2`, solver `lbfgs`):** **0** exact-zero coefficients.
- **L1 Logistic Regression (`l1_ratio=1.0`, `alpha=5.0`, equivalent to `C=0.2`, solver `liblinear`):** **15** exact-zero coefficients (`lbfgs` does not support L1 regularization).
- **Features removed by L1 (15):** `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `order_dayofweek`, `delay_ratio`, `membership_level_code`, `cuisine_category_North Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `segment_0`, `segment_1`, `distance_band_Short`.
- **Random Forest out-of-bag (OOB) score:** **0.9047**.

### Top 10 Impurity Importances vs. Test Permutation Importance (`scoring="roc_auc"`)

| feature | impurity_importance | perm_auc_mean | perm_auc_std |
| --- | --- | --- | --- |
| delay_ratio | 0.1076 | 0.0357 | 0.0174 |
| delay_min | 0.1004 | 0.0361 | 0.0180 |
| actual_delivery_min | 0.0929 | 0.0144 | 0.0095 |
| value_per_item | 0.0556 | -0.0047 | 0.0103 |
| order_value_inr | 0.0529 | -0.0024 | 0.0051 |
| customer_tenure_days | 0.0528 | 0.0102 | 0.0048 |
| delivery_distance_km | 0.0522 | -0.0039 | 0.0082 |
| avg_order_value_inr | 0.0516 | 0.0007 | 0.0074 |
| restaurant_rating | 0.0508 | 0.0139 | 0.0133 |
| promised_eta_min | 0.0443 | -0.0033 | 0.0079 |

**Business sense check:** `delay_min`, `delay_ratio`, `actual_delivery_min`, and `restaurant_rating` sit near the top, which aligns directly with delivery-care reality — late orders and lower-rated restaurants drive most refund requests. High-cardinality numeric columns such as `value_per_item`, `order_value_inr`, `delivery_distance_km`, and `promised_eta_min` show near-zero or slightly negative permutation ROC AUC, meaning they carry little real signal once delay and rating are known even though tree impurity splits rank them high.

## 8. Fairness Check (`Metro` vs. `Tier-2` at `RISK_THRESHOLD = 0.2`)

| group | n_samples | n_positives | predicted_risky_rate | recall | precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.1183 | 0.4478 | 0.4000 |
| Tier-2 | 166 | 18 | 0.1988 | 0.5556 | 0.3030 |

| Metric | Absolute Gap (`Metro` vs. `Tier-2`) |
| --- | --- |
| Demographic Parity (Predicted Risky Share) | 0.0805 |
| Equalized Odds — Recall | 0.1078 |
| Equalized Odds — Precision | 0.0970 |

**Assessment:** `Tier-2` has a higher underlying refund rate (13.10% vs. 10.05% in EDA) due to longer delivery delays, so flagging a larger share of `Tier-2` orders reflects operational risk rather than pure bias. However, **these gaps are indicative only** because `Tier-2` contains only **18 positive orders** in the test set — a single missed or caught order shifts recall by ~5 percentage points. **Mitigation if gaps prove unacceptable at scale:** calibrate separate group-aware thresholds on a larger validation set and add human review before taking any negative action on high-risk orders (matching policy P12).
