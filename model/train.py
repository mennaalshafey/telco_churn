"""
Telco Churn Classification Model
=================================
Trains an XGBoost classifier on the Telco dataset with full preprocessing pipeline.
Outputs: model artifacts + evaluation report saved to artifacts/
"""

import pandas as pd
import numpy as np
import joblib
import json
import warnings
import os
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    accuracy_score, f1_score, precision_score, recall_score
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "churn.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# 1. Load & Clean
# ─────────────────────────────────────────────
def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    # Fix Total_Charges — coerce spaces to NaN, then impute
    df["Total_Charges"] = pd.to_numeric(df["Total_Charges"].str.strip(), errors="coerce")
    df["Total_Charges"].fillna(df["Monthly_Charges"] * df["tenure"], inplace=True)

    # Drop non-predictive ID
    df.drop(columns=["customerID"], inplace=True)

    # Encode target
    df["Churn"] = (df["Churn"].str.strip() == "Yes").astype(int)

    return df


# ─────────────────────────────────────────────
# 2. Feature Engineering
# ─────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that improve churn signal."""
    # Average monthly spend relative to tenure
    df["avg_monthly_spend"] = df.apply(
        lambda r: r["Total_Charges"] / r["tenure"] if r["tenure"] > 0 else r["Monthly_Charges"],
        axis=1,
    )
    # How many add-on services does the customer have?
    addon_cols = [
        "Online_Security", "Online_Backup", "Device_Protection",
        "Tech_Support", "Streaming_TV", "Streaming_Movies",
    ]
    df["num_addons"] = df[addon_cols].apply(
        lambda row: sum(1 for v in row if str(v).strip().lower() == "yes"), axis=1
    )
    # Binary: is the customer on a long-term contract?
    df["long_term_contract"] = df["Contract"].apply(
        lambda c: 1 if c.strip() in ("One year", "Two year", "Two years") else 0
    )
    return df


# ─────────────────────────────────────────────
# 3. Column definitions
# ─────────────────────────────────────────────
BINARY_COLS = [
    "gender", "Is_Married", "Dependents", "Phone_Service",
    "Paperless_Billing", "Churn",
]
YES_NO_COLS = [
    "Online_Security", "Online_Backup", "Device_Protection",
    "Tech_Support", "Streaming_TV", "Streaming_Movies", "Dual",
]
ORDINAL_COLS = ["Contract"]          # ordered: month→1yr→2yr
NOMINAL_COLS = ["Internet_Service", "Payment_Method"]
NUMERIC_COLS = [
    "Senior_Citizen", "tenure", "Monthly_Charges", "Total_Charges",
    "avg_monthly_spend", "num_addons", "long_term_contract",
]

CONTRACT_ORDER = [["Month-to-month", "One year", "Two year", "Two years"]]


def build_preprocessor():
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    yes_no_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[["No", "No internet service", "No phone service", "Yes"]] * len(YES_NO_COLS),
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    ordinal_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=CONTRACT_ORDER,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    nominal_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])

    binary_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[["Female", "Male"], ["No", "Yes"], ["No", "Yes"],
                        ["No", "Yes"], ["No", "Yes"]],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    preprocessor = ColumnTransformer([
        ("num",     numeric_transformer,  NUMERIC_COLS),
        ("yes_no",  yes_no_transformer,   YES_NO_COLS),
        ("ordinal", ordinal_transformer,  ORDINAL_COLS),
        ("nominal", nominal_transformer,  NOMINAL_COLS),
        ("binary",  binary_transformer,   ["gender", "Is_Married", "Dependents",
                                           "Phone_Service", "Paperless_Billing"]),
    ], remainder="drop")

    return preprocessor


# ─────────────────────────────────────────────
# 4. Train
# ─────────────────────────────────────────────
def train(data_path: str):
    print("=" * 60)
    print("  Telco Churn Model — Training Pipeline")
    print("=" * 60)

    df = load_and_clean(data_path)
    df = engineer_features(df)
    print(f"✔ Loaded {len(df)} rows | Churn rate: {df['Churn'].mean():.1%}")

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()

    # XGBoost — scale_pos_weight handles imbalance
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    spw = neg / pos

    model = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   model),
    ])

    print("\n▶ Fitting model …")
    pipeline.fit(X_train, y_train)

    # ── Evaluation ──
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred),  4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall":    round(recall_score(y_test, y_pred),    4),
        "f1":        round(f1_score(y_test, y_pred),        4),
        "roc_auc":   round(roc_auc_score(y_test, y_proba),  4),
    }

    print("\n── Test-set metrics ──────────────────")
    for k, v in metrics.items():
        print(f"   {k:<12} {v}")

    print("\n── Classification report ─────────────")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    # Cross-val
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"── 5-fold CV AUC: {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
    metrics["cv_auc_mean"] = round(cv_auc.mean(), 4)
    metrics["cv_auc_std"]  = round(cv_auc.std(),  4)

    # Feature importance (from XGBoost, mapped back to column names)
    feature_names = (
        NUMERIC_COLS + YES_NO_COLS + ORDINAL_COLS + NOMINAL_COLS +
        ["gender", "Is_Married", "Dependents", "Phone_Service", "Paperless_Billing"]
    )
    importances = model.feature_importances_
    feat_imp = sorted(
        zip(feature_names, importances), key=lambda x: x[1], reverse=True
    )[:10]
    print("\n── Top-10 Feature Importances ────────")
    for f, imp in feat_imp:
        print(f"   {f:<30} {imp:.4f}")

    # ── Save artifacts ──
    joblib.dump(pipeline, ARTIFACTS_DIR / "churn_model.pkl")
    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(ARTIFACTS_DIR / "feature_importance.json", "w") as f:
        json.dump([{"feature": k, "importance": round(float(v), 4)} for k, v in feat_imp], f, indent=2)

    # Save schema for chatbot to know what fields to collect
    schema = {
        "numeric":  NUMERIC_COLS,
        "yes_no":   YES_NO_COLS,
        "ordinal":  ORDINAL_COLS,
        "nominal":  NOMINAL_COLS,
        "binary":   ["gender", "Is_Married", "Dependents", "Phone_Service", "Paperless_Billing"],
        "engineered": ["avg_monthly_spend", "num_addons", "long_term_contract"],
    }
    with open(ARTIFACTS_DIR / "schema.json", "w") as f:
        json.dump(schema, f, indent=2)

    print(f"\n✔ Artifacts saved to {ARTIFACTS_DIR}")
    print("=" * 60)
    return pipeline, metrics


if __name__ == "__main__":
    import sys
    data_path = sys.argv[1] if len(sys.argv) > 1 else str(DATA_PATH)
    train(data_path)
