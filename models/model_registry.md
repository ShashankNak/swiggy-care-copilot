# Model Registry

| Version | File | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` (80% stratified train) | LogisticRegression (baseline) | default untuned baseline | 0.7919 | 0.3429 | 2026-12-22 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` (80% stratified train) | XGBoost (tuned) | `{'subsample': 0.7, 'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.02, 'colsample_bytree': 1.0}` | 0.7896 | 0.3462 | 2026-12-22 |

**Active serving threshold (`RISK_THRESHOLD` in `src/predict.py`):** `0.2` (selected from cost model FP = INR 15, FN = INR 120).
