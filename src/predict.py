"""Parts B & F: Refund-risk model loading, single-order and batch inference."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.features import build_features

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"

# Updated after running src/train.py cost-threshold evaluation
RISK_THRESHOLD: float = 0.2

SEGMENT_CATEGORIES = [0, 1, 2]
DISTANCE_BAND_CATEGORIES = ["Very Short", "Short", "Medium", "Long"]

_MODEL_CACHE: dict[str, dict] = {}
_SEG_LOOKUP_CACHE: dict[str, int] | None = None
_SEGMENTER_CACHE: dict | None = None


def load_model(version: str = "v2") -> dict:
    """Load a serialized refund-risk model bundle ('v1' or 'v2')."""
    if version not in ("v1", "v2"):
        raise ValueError(f"Unsupported model version '{version}'. Expected 'v1' or 'v2'.")
    if version not in _MODEL_CACHE:
        path = MODELS_DIR / f"model_{version}.pkl"
        _MODEL_CACHE[version] = joblib.load(path)
    return _MODEL_CACHE[version]


def _get_segment_lookup() -> dict[str, int]:
    """Load customer_id -> segment mapping from data/processed/customer_segments.csv."""
    global _SEG_LOOKUP_CACHE
    if _SEG_LOOKUP_CACHE is None:
        seg_df = pd.read_csv(PROCESSED_DIR / "customer_segments.csv")
        _SEG_LOOKUP_CACHE = dict(zip(seg_df["customer_id"].astype(str), seg_df["segment"].astype(int)))
    return _SEG_LOOKUP_CACHE


def _get_segmenter() -> dict:
    """Load fitted scaler + K-Means segmenter for unseen customers."""
    global _SEGMENTER_CACHE
    if _SEGMENTER_CACHE is None:
        _SEGMENTER_CACHE = joblib.load(MODELS_DIR / "segmenter.pkl")
    return _SEGMENTER_CACHE


def prepare_model_matrix(orders_df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Convert cleaned orders into the exact encoded matrix expected by the model."""
    feat_df = build_features(orders_df)

    # Attach segment by customer_id lookup; fall back to fitted K-Means for unseen IDs
    seg_lookup = _get_segment_lookup()
    cust_ids = feat_df["customer_id"].astype(str)
    segments = cust_ids.map(seg_lookup)

    if segments.isna().any():
        segmenter = _get_segmenter()
        missing_mask = segments.isna()
        cluster_cols = segmenter["cluster_cols"]
        X_unseen = segmenter["scaler"].transform(orders_df.loc[missing_mask, cluster_cols])
        segments.loc[missing_mask] = segmenter["kmeans"].predict(X_unseen)

    feat_df["segment"] = segments.astype(int)

    # Fixed-category one-hot encoding for segment and distance_band
    feat_df["segment"] = pd.Categorical(feat_df["segment"], categories=SEGMENT_CATEGORIES)
    feat_df["distance_band"] = pd.Categorical(feat_df["distance_band"], categories=DISTANCE_BAND_CATEGORIES)
    encoded = pd.get_dummies(
        feat_df,
        columns=["segment", "distance_band"],
        prefix=["segment", "distance_band"],
        dtype=int,
    )

    return encoded.reindex(columns=feature_columns, fill_value=0)


def _predict_probs_from_df(orders_df: pd.DataFrame, version: str = "v2") -> np.ndarray:
    """Shared probability computation so predict_one and predict_batch stay identical."""
    bundle = load_model(version)
    X = prepare_model_matrix(orders_df, bundle["feature_columns"])
    if bundle.get("scaler") is not None:
        X_in = bundle["scaler"].transform(X)
    else:
        X_in = X
    probs = bundle["model"].predict_proba(X_in)[:, 1]
    return np.asarray(probs, dtype=float)


def predict_one(order_dict: dict, version: str = "v2") -> float:
    """Return refund-risk probability for a single cleaned order dictionary."""
    row_df = pd.DataFrame([order_dict])
    return float(_predict_probs_from_df(row_df, version=version)[0])


def predict_batch(
    input_csv: str | Path,
    output_csv: str | Path | None = None,
    version: str = "v2",
) -> pd.DataFrame:
    """Score a CSV of cleaned orders and optionally write probabilities and flags."""
    df = pd.read_csv(input_csv)
    probs = _predict_probs_from_df(df, version=version)
    flags = (probs >= RISK_THRESHOLD).astype(bool)

    result = pd.DataFrame({
        "order_id": df["order_id"].astype(str) if "order_id" in df.columns else np.arange(len(df)),
        "risk_probability": probs,
        "is_high_risk": flags,
    })
    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(out_path, index=False)
    return result
