"""
Business Rules Engine & Cost-Based Decision Logic (DS-505 Scenario 5).

Implements 6 deterministic fraud rules for Petrol Pump Card Payments and
combines them with the ML model probability score to output:
- Approve
- Review
- Block
"""

from typing import Dict, List, Tuple


# Default business cost parameters (PKR)
COST_MISSED_FRAUD = 15000.0   # Average financial loss per False Negative (FN)
COST_MANUAL_REVIEW = 450.0    # Analyst review cost per flagged transaction


def evaluate_business_rules(tx: Dict) -> Tuple[List[str], str]:
    """
    Evaluate 6 petrol pump fraud business rules on a single transaction.

    Returns:
        triggered_rules: list of rule IDs and reasons triggered
        highest_action: 'Block', 'Review', or 'None'
    """
    triggered = []
    highest_action = "None"

    litres = float(tx.get("litres", 0.0))
    amount = float(tx.get("amount_pkr", 0.0))
    distance = float(tx.get("distance_from_home_km", 0.0))
    mins_last = float(tx.get("mins_since_last_tx", 999.0))
    tx_1h = int(tx.get("tx_count_1h", 1))
    is_new_station = bool(tx.get("is_new_station", False))
    is_night = bool(tx.get("is_night_tx", False))

    # Rule 1: Same card used at two pumps within minutes
    if mins_last <= 5.0 and tx_1h >= 2:
        triggered.append("R1: Rapid velocity — same card used again within 5 minutes")
        highest_action = "Block"

    # Rule 2: Unusually large fuel volume
    if litres >= 110.0:
        triggered.append("R2: Unusually large fuel volume (>= 110 L)")
        highest_action = "Block"

    # Rule 3: Repeated small fills (card testing)
    if litres <= 4.5 and tx_1h >= 4:
        triggered.append("R3: Repeated small fills (>= 4 fills in 1 hour)")
        if highest_action != "Block":
            highest_action = "Review"

    # Rule 4: High amount at a new station far from home
    if amount >= 25000.0 and is_new_station and distance >= 25.0:
        triggered.append("R4: High amount (>= PKR 25,000) at new distant station")
        if highest_action != "Block":
            highest_action = "Review"

    # Rule 5: Late-night high-volume purchase
    if is_night and litres >= 70.0:
        triggered.append("R5: Late-night high-volume fill (>= 70 L)")
        if highest_action != "Block":
            highest_action = "Review"

    # Rule 6: Extreme distance from home station
    if distance >= 70.0 and is_new_station:
        triggered.append("R6: Extreme distance (>= 70 km) from home station")
        if highest_action != "Block":
            highest_action = "Review"

    return triggered, highest_action


def make_final_decision(
    fraud_prob: float,
    tx: Dict,
    review_threshold: float = 0.35,
    block_threshold: float = 0.75,
) -> Dict:
    """
    Combine ML fraud probability score with business rules into Approve / Review / Block.
    """
    rules_triggered, rule_action = evaluate_business_rules(tx)

    if fraud_prob >= block_threshold or rule_action == "Block":
        decision = "Block"
    elif fraud_prob >= review_threshold or rule_action == "Review":
        decision = "Review"
    else:
        decision = "Approve"

    if rules_triggered:
        reason = "; ".join(rules_triggered)
    elif decision == "Block":
        reason = f"High ML fraud score ({fraud_prob:.2%})"
    elif decision == "Review":
        reason = f"Moderate ML fraud score ({fraud_prob:.2%})"
    else:
        reason = "Low risk — no rules triggered"

    return {
        "decision": decision,
        "fraud_probability": round(float(fraud_prob), 4),
        "reason": reason,
        "rules_triggered_count": len(rules_triggered),
    }


def calculate_decision_cost(fn: int, fp: int, tp: int) -> Dict[str, float]:
    """Calculate total business cost of missed fraud vs manual reviews."""
    missed_fraud_cost = fn * COST_MISSED_FRAUD
    review_cost = (fp + tp) * COST_MANUAL_REVIEW
    return {
        "missed_fraud_cost_pkr": missed_fraud_cost,
        "manual_review_cost_pkr": review_cost,
        "total_cost_pkr": missed_fraud_cost + review_cost,
    }
