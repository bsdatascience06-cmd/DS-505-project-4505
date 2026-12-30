"""
Synthetic Petrol Pump Card Payment Data Generator.

Generates a reproducible, imbalanced dataset (25,000 transactions, 250 customers,
4 data types) including the 3 compulsory DS-505 Scenario 5 fraud patterns:
1. Same card used at two pumps within minutes (impossible/velocity switch)
2. Unusually large fuel volume
3. Repeated small fills (card testing / split transactions)

Also injects subtle overlap:
- Normal-looking fraud cases
- Suspicious-looking genuine cases
"""

from pathlib import Path
import numpy as np
import pandas as pd


RANDOM_SEED = 42
N_TRANSACTIONS = 25000
N_CUSTOMERS = 250
N_STATIONS = 15

FUEL_PRICES = {
    "Petrol": 280.0,
    "Hi-Octane": 310.0,
    "Diesel": 290.0,
    "CNG": 210.0,
}

CARD_TYPES = ["Debit", "Credit", "Fleet"]
PAYMENT_METHODS = ["Chip", "Contactless", "Swipe"]
CUSTOMER_SEGMENTS = ["Personal", "Commercial", "Ride-Hailing"]


def generate_transactions(
    n_transactions: int = N_TRANSACTIONS,
    n_customers: int = N_CUSTOMERS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate synthetic petrol pump card payment transactions."""
    rng = np.random.default_rng(seed)

    # Customer profiles
    customer_ids = [f"CUST_{i:04d}" for i in range(1, n_customers + 1)]
    customer_segments = rng.choice(CUSTOMER_SEGMENTS, size=n_customers, p=[0.60, 0.25, 0.15])
    customer_home_station = rng.integers(1, N_STATIONS + 1, size=n_customers)
    cust_seg_map = dict(zip(customer_ids, customer_segments))
    cust_station_map = dict(zip(customer_ids, customer_home_station))

    # Base timestamps over 90 days
    start_ts = pd.Timestamp("2026-01-01 00:00:00")
    random_seconds = rng.integers(0, 90 * 24 * 3600, size=n_transactions)
    timestamps = pd.to_datetime(start_ts) + pd.to_timedelta(random_seconds, unit="s")

    chosen_customers = rng.choice(customer_ids, size=n_transactions)
    fuel_types = rng.choice(list(FUEL_PRICES.keys()), size=n_transactions, p=[0.55, 0.15, 0.22, 0.08])
    card_types = rng.choice(CARD_TYPES, size=n_transactions, p=[0.50, 0.35, 0.15])
    payment_methods = rng.choice(PAYMENT_METHODS, size=n_transactions, p=[0.45, 0.40, 0.15])

    # Genuine fuel litres based on customer segment
    litres = np.zeros(n_transactions)
    for i, cid in enumerate(chosen_customers):
        seg = cust_seg_map[cid]
        if seg == "Personal":
            litres[i] = rng.normal(loc=22.0, scale=8.0)
        elif seg == "Commercial":
            litres[i] = rng.normal(loc=55.0, scale=15.0)
        else:
            litres[i] = rng.normal(loc=18.0, scale=6.0)
    litres = np.clip(litres, 3.0, 95.0)

    # Amounts
    unit_prices = np.array([FUEL_PRICES[f] for f in fuel_types])
    amounts = np.round(litres * unit_prices, 2)

    # Station & pump ids
    station_ids = np.array([
        cust_station_map[c] if rng.random() < 0.72 else int(rng.integers(1, N_STATIONS + 1))
        for c in chosen_customers
    ])
    pump_ids = rng.integers(1, 9, size=n_transactions)

    # Distance from home (km)
    distance_km = np.where(
        station_ids == np.array([cust_station_map[c] for c in chosen_customers]),
        rng.gamma(shape=2.0, scale=1.5, size=n_transactions),
        rng.gamma(shape=3.0, scale=7.0, size=n_transactions),
    )
    distance_km = np.round(np.clip(distance_km, 0.1, 120.0), 2)

    # Default behavioral features
    mins_since_last_tx = np.round(rng.exponential(scale=1800.0, size=n_transactions) + 15.0, 1)
    tx_count_1h = rng.choice([1, 2], size=n_transactions, p=[0.96, 0.04])
    is_new_station = station_ids != np.array([cust_station_map[c] for c in chosen_customers])
    is_night_tx = np.isin(timestamps.hour, [0, 1, 2, 3, 4, 23])

    # Labels & fraud pattern tracker
    is_fraud = np.zeros(n_transactions, dtype=int)
    fraud_pattern = np.array(["genuine"] * n_transactions, dtype=object)

    # Inject ~2.2% Fraud (550 transactions across 4 categories)
    fraud_indices = rng.choice(n_transactions, size=550, replace=False)

    # Pattern 1: Same card used at two pumps within minutes (200 cases)
    p1_idx = fraud_indices[:200]
    mins_since_last_tx[p1_idx] = np.round(rng.uniform(0.5, 4.5, size=len(p1_idx)), 1)
    tx_count_1h[p1_idx] = rng.integers(2, 5, size=len(p1_idx))
    is_new_station[p1_idx] = rng.random(len(p1_idx)) < 0.70
    distance_km[p1_idx] = np.round(rng.uniform(8.0, 95.0, size=len(p1_idx)), 2)
    is_fraud[p1_idx] = 1
    fraud_pattern[p1_idx] = "two_pumps_within_minutes"

    # Pattern 2: Unusually large fuel volume (160 cases)
    p2_idx = fraud_indices[200:360]
    litres[p2_idx] = np.round(rng.uniform(110.0, 220.0, size=len(p2_idx)), 2)
    amounts[p2_idx] = np.round(litres[p2_idx] * unit_prices[p2_idx], 2)
    is_night_tx[p2_idx] = rng.random(len(p2_idx)) < 0.55
    is_fraud[p2_idx] = 1
    fraud_pattern[p2_idx] = "unusually_large_volume"

    # Pattern 3: Repeated small fills (130 cases)
    p3_idx = fraud_indices[360:490]
    litres[p3_idx] = np.round(rng.uniform(1.0, 4.0, size=len(p3_idx)), 2)
    amounts[p3_idx] = np.round(litres[p3_idx] * unit_prices[p3_idx], 2)
    tx_count_1h[p3_idx] = rng.integers(4, 9, size=len(p3_idx))
    mins_since_last_tx[p3_idx] = np.round(rng.uniform(1.0, 9.0, size=len(p3_idx)), 1)
    is_fraud[p3_idx] = 1
    fraud_pattern[p3_idx] = "repeated_small_fills"

    # Pattern 4: Normal-looking fraud (60 cases — hard cases so task is not trivial)
    p4_idx = fraud_indices[490:]
    is_fraud[p4_idx] = 1
    fraud_pattern[p4_idx] = "stealth_normal_looking_fraud"

    # Inject ~1.5% suspicious-looking genuine transactions (hard negatives)
    genuine_pool = np.where(is_fraud == 0)[0]
    hard_neg_idx = rng.choice(genuine_pool, size=350, replace=False)
    litres[hard_neg_idx[:150]] = np.round(rng.uniform(85.0, 125.0, size=150), 2)
    amounts[hard_neg_idx[:150]] = np.round(litres[hard_neg_idx[:150]] * unit_prices[hard_neg_idx[:150]], 2)
    mins_since_last_tx[hard_neg_idx[150:]] = np.round(rng.uniform(2.0, 8.0, size=200), 1)
    tx_count_1h[hard_neg_idx[150:]] = rng.integers(2, 4, size=200)

    df = pd.DataFrame({
        "transaction_id": [f"TXN_{i:06d}" for i in range(1, n_transactions + 1)],
        "timestamp": timestamps,
        "customer_id": chosen_customers,
        "customer_segment": [cust_seg_map[c] for c in chosen_customers],
        "station_id": [f"STN_{s:02d}" for s in station_ids],
        "pump_id": [f"PUMP_{p}" for p in pump_ids],
        "fuel_type": fuel_types,
        "card_type": card_types,
        "payment_method": payment_methods,
        "litres": np.round(litres, 2),
        "amount_pkr": np.round(amounts, 2),
        "distance_from_home_km": distance_km,
        "mins_since_last_tx": mins_since_last_tx,
        "tx_count_1h": tx_count_1h,
        "is_new_station": is_new_station.astype(bool),
        "is_night_tx": is_night_tx.astype(bool),
        "fraud_pattern": fraud_pattern,
        "is_fraud": is_fraud,
    })

    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def main() -> None:
    """Save full dataset and a small sample (for Git submission)."""
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    df = generate_transactions()
    full_path = raw_dir / "petrol_pump_transactions.csv"
    sample_path = raw_dir / "sample_petrol_pump_transactions.csv"

    df.to_csv(full_path, index=False)
    df.head(500).to_csv(sample_path, index=False)

    fraud_rate = df["is_fraud"].mean() * 100
    print(f"Saved full dataset: {full_path} ({df.shape[0]:,} rows, {df.shape[1]} cols)")
    print(f"Saved sample dataset: {sample_path} (500 rows)")
    print(f"Unique customers: {df['customer_id'].nunique()}")
    print(f"Fraud rate: {fraud_rate:.2f}% ({df['is_fraud'].sum():,} fraud / {(df['is_fraud']==0).sum():,} genuine)")
    print("\nFraud Pattern Breakdown:")
    print(df["fraud_pattern"].value_counts().to_string())


if __name__ == "__main__":
    main()
