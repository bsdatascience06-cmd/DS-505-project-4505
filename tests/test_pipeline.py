"""Unit tests for DS-505 Petrol Pump Fraud Detection System (6 tests)."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.business_rules import evaluate_business_rules, make_final_decision, calculate_decision_cost
from src.statistical_eval import wilson_ci, interpret_kappa


def test_rule_1_rapid_velocity():
    tx = {"mins_since_last_tx": 2.0, "tx_count_1h": 3, "litres": 20.0}
    rules, action = evaluate_business_rules(tx)
    assert any("R1" in r for r in rules)
    assert action == "Block"


def test_rule_2_large_volume():
    tx = {"mins_since_last_tx": 600.0, "tx_count_1h": 1, "litres": 150.0}
    rules, action = evaluate_business_rules(tx)
    assert any("R2" in r for r in rules)
    assert action == "Block"


def test_rule_3_repeated_small_fills():
    tx = {"mins_since_last_tx": 10.0, "tx_count_1h": 5, "litres": 3.0}
    rules, action = evaluate_business_rules(tx)
    assert any("R3" in r for r in rules)
    assert action == "Review"


def test_final_decision_approve_low_risk():
    tx = {"mins_since_last_tx": 1200.0, "tx_count_1h": 1, "litres": 25.0, "amount_pkr": 7000.0}
    res = make_final_decision(0.05, tx)
    assert res["decision"] == "Approve"


def test_wilson_ci_bounds():
    low, high = wilson_ci(80, 100)
    assert 0.0 <= low < 0.80 < high <= 1.0


def test_kappa_interpretation():
    assert interpret_kappa(0.85) == "Almost Perfect"
    assert interpret_kappa(0.65) == "Substantial"
    cost = calculate_decision_cost(fn=2, fp=5, tp=10)
    assert cost["total_cost_pkr"] == (2 * 15000.0) + (15 * 450.0)
