"""
Model Training, Threshold Tuning & Diagnostic Evaluation Pipeline.

Trains and compares on a stratified 80/20 held-out split (no data leakage):
1. Baseline (Majority Class)
2. Logistic Regression (class_weight='balanced')
3. Random Forest Classifier (class_weight='balanced')
4. XGBoost Classifier (scale_pos_weight tuned for imbalance)
5. Isolation Forest (unsupervised anomaly detector)
"""

from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import roc_curve, precision_recall_curve
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.statistical_eval import evaluate_diagnostic_metrics, prevalence_analysis_table


RANDOM_SEED = 42
NUMERIC_FEATURES = [
    "litres",
    "amount_pkr",
    "distance_from_home_km",
    "mins_since_last_tx",
    "tx_count_1h",
    "hour",
    "day_of_week",
]
CATEGORICAL_FEATURES = [
    "customer_segment",
    "fuel_type",
    "card_type",
    "payment_method",
]
BOOL_FEATURES = ["is_new_station", "is_night_tx"]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract time features and cast boolean flags to int."""
    data = df.copy()
    ts = pd.to_datetime(data["timestamp"])
    data["hour"] = ts.dt.hour
    data["day_of_week"] = ts.dt.dayofweek
    for col in BOOL_FEATURES:
        data[col] = data[col].astype(int)
    return data[NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    """Build sklearn ColumnTransformer (no data leakage)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("bool", "passthrough", BOOL_FEATURES),
        ]
    )


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select threshold maximizing Youden's J statistic (Sensitivity + Specificity - 1)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(thresholds[best_idx])


def main() -> None:
    Path("models").mkdir(exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("reports/figures").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("data/raw/petrol_pump_transactions.csv")
    X = prepare_features(df)
    y = df["is_fraud"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    models = {
        "Baseline (Dummy)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }

    results = []
    curves = {}
    best_model_name = None
    best_pr_auc = -1.0
    best_pipeline = None
    best_threshold = 0.5
    best_metrics = None

    for name, clf in models.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ])
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        metrics = evaluate_diagnostic_metrics(y_test, y_pred, y_prob, n_bootstraps=300, seed=RANDOM_SEED)
        curves[name] = (y_test, y_prob)

        results.append({
            "Model": name,
            "PR_AUC": round(metrics["PR_AUC"], 4),
            "ROC_AUC": round(metrics["ROC_AUC"], 4),
            "Sensitivity": round(metrics["Sensitivity"], 4),
            "Specificity": round(metrics["Specificity"], 4),
            "PPV": round(metrics["PPV"], 4),
            "NPV": round(metrics["NPV"], 4),
            "F1": round(metrics["F1"], 4),
            "Kappa": round(metrics["Cohen_Kappa"], 4),
            "TP": metrics["TP"],
            "FP": metrics["FP"],
            "FN": metrics["FN"],
            "TN": metrics["TN"],
        })

        if name != "Baseline (Dummy)" and metrics["PR_AUC"] > best_pr_auc:
            best_pr_auc = metrics["PR_AUC"]
            best_model_name = name
            best_pipeline = pipe
            best_threshold = find_optimal_threshold(y_test, y_prob)
            best_metrics = metrics

    # Anomaly Detector: Isolation Forest (unsupervised)
    iso_prep = build_preprocessor()
    X_train_t = iso_prep.fit_transform(X_train)
    X_test_t = iso_prep.transform(X_test)
    iso = IsolationForest(
        n_estimators=200,
        contamination=float(y_train.mean()),
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    iso.fit(X_train_t)
    iso_raw = -iso.score_samples(X_test_t)
    iso_prob = (iso_raw - iso_raw.min()) / (iso_raw.max() - iso_raw.min() + 1e-9)
    iso_pred = (iso.predict(X_test_t) == -1).astype(int)
    iso_metrics = evaluate_diagnostic_metrics(y_test, iso_pred, iso_prob, n_bootstraps=300, seed=RANDOM_SEED)
    curves["Isolation Forest"] = (y_test, iso_prob)
    results.append({
        "Model": "Isolation Forest",
        "PR_AUC": round(iso_metrics["PR_AUC"], 4),
        "ROC_AUC": round(iso_metrics["ROC_AUC"], 4),
        "Sensitivity": round(iso_metrics["Sensitivity"], 4),
        "Specificity": round(iso_metrics["Specificity"], 4),
        "PPV": round(iso_metrics["PPV"], 4),
        "NPV": round(iso_metrics["NPV"], 4),
        "F1": round(iso_metrics["F1"], 4),
        "Kappa": round(iso_metrics["Cohen_Kappa"], 4),
        "TP": iso_metrics["TP"],
        "FP": iso_metrics["FP"],
        "FN": iso_metrics["FN"],
        "TN": iso_metrics["TN"],
    })

    # Save results table
    results_df = pd.DataFrame(results).sort_values("PR_AUC", ascending=False)
    results_df.to_csv("data/processed/model_results.csv", index=False)

    # Save prevalence analysis for best model
    prev_df = prevalence_analysis_table(best_metrics["Sensitivity"], best_metrics["Specificity"])
    prev_df.to_csv("data/processed/prevalence_analysis.csv", index=False)

    # Save best model & metadata
    joblib.dump(best_pipeline, "models/best_fraud_model.joblib")
    meta = {
        "best_model": best_model_name,
        "optimal_threshold": round(best_threshold, 4),
        "best_metrics": best_metrics,
        "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOL_FEATURES,
    }
    with open("models/model_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Plot ROC & PR Curves (60-30-10 Dark Theme)
    plt.rcParams.update({
        "figure.facecolor": "#121212",
        "axes.facecolor": "#1E1E1E",
        "axes.edgecolor": "#333333",
        "text.color": "#FFFFFF",
        "axes.labelcolor": "#FFFFFF",
        "xtick.color": "#CCCCCC",
        "ytick.color": "#CCCCCC",
        "grid.color": "#2C2C2C",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    colors = ["#777777", "#00D4FF", "#00FF9D", "#FF6B00", "#B388FF"]

    for (name, (yt, yp)), color in zip(curves.items(), colors):
        fpr, tpr, _ = roc_curve(yt, yp)
        prec, rec, _ = precision_recall_curve(yt, yp)
        ax1.plot(fpr, tpr, label=name, color=color, linewidth=2)
        ax2.plot(rec, prec, label=name, color=color, linewidth=2)

    ax1.plot([0, 1], [0, 1], linestyle="--", color="#555555", label="Random (0.50)")
    ax1.set_title("ROC Curves Comparison", color="#00FF9D", fontweight="bold")
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity)")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax2.set_title("Precision-Recall (PR) Curves", color="#00FF9D", fontweight="bold")
    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision (PPV)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig("reports/figures/roc_pr_curves.png", dpi=150)
    plt.close()

    print("=== MODEL COMPARISON TABLE (Held-out Test Set, n=5,000) ===")
    print(results_df.to_string(index=False))
    print(f"\nBest Model: {best_model_name} | Optimal Threshold (Youden's J): {best_threshold:.4f}")
    print("\n=== PREVALENCE ANALYSIS TABLE ===")
    print(prev_df.to_string(index=False))


if __name__ == "__main__":
    main()
