"""
Batch Prediction CLI Script (DS-505 Core Requirement).

Usage:
    python src/predict.py --input data/raw/sample_petrol_pump_transactions.csv --output data/processed/scored_transactions.csv
"""

import argparse
from pathlib import Path
import json
import sys
import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.train_models import prepare_features
from src.business_rules import make_final_decision


def score_transactions(input_csv: str, output_csv: str) -> pd.DataFrame:
    """Load saved pipeline, score CSV transactions, and write decision + reason."""
    model = joblib.load("models/best_fraud_model.joblib")
    meta_path = Path("models/model_metadata.json")
    threshold = 0.35
    if meta_path.exists():
        with open(meta_path, "r") as f:
            meta = json.load(f)
            threshold = float(meta.get("optimal_threshold", 0.35))

    df = pd.read_csv(input_csv)
    X = prepare_features(df)
    probs = model.predict_proba(X)[:, 1]

    decisions = []
    reasons = []
    for i, row in df.iterrows():
        res = make_final_decision(probs[i], row.to_dict(), review_threshold=threshold, block_threshold=0.75)
        decisions.append(res["decision"])
        reasons.append(res["reason"])

    out = df.copy()
    out["fraud_probability"] = probs.round(4)
    out["decision"] = decisions
    out["reason"] = reasons

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"Scored {len(out)} transactions -> {output_csv}")
    print(out["decision"].value_counts().to_string())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score petrol pump transactions for fraud.")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--output", required=True, help="Path to output scored CSV file")
    args = parser.parse_args()
    score_transactions(args.input, args.output)


if __name__ == "__main__":
    main()
