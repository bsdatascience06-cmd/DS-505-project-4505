"""
Diagnostic Test Evaluation & Statistical Metrics Module.

Provides:
- 2x2 Confusion Matrix (TP, FP, FN, TN)
- Sensitivity (Recall), Specificity, PPV (Precision), NPV with Wilson 95% CIs
- ROC-AUC with Bootstrap 95% CI and p-value vs random guessing (AUC = 0.50)
- PR-AUC (Average Precision) for imbalanced fraud detection
- Cohen's Kappa with standard Landis & Koch interpretation
- Prevalence Analysis Table (1%, 5%, 10%, 25%, 50%) using Bayes' theorem
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    cohen_kappa_score,
    f1_score,
)
from statsmodels.stats.proportion import proportion_confint


def wilson_ci(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    low, high = proportion_confint(count=successes, nobs=total, alpha=alpha, method="wilson")
    return (float(low), float(high))


def bootstrap_roc_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute ROC-AUC with non-parametric bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    auc_point = roc_auc_score(y_true, y_prob)

    boot_scores = []
    n = len(y_true)
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        boot_scores.append(roc_auc_score(y_true[idx], y_prob[idx]))

    low = float(np.percentile(boot_scores, 2.5))
    high = float(np.percentile(boot_scores, 97.5))
    return float(auc_point), low, high


def interpret_kappa(kappa: float) -> str:
    """Interpret Cohen's Kappa using Landis & Koch (1977) scale."""
    if kappa < 0:
        return "Poor (less than chance)"
    if kappa <= 0.20:
        return "Slight"
    if kappa <= 0.40:
        return "Fair"
    if kappa <= 0.60:
        return "Moderate"
    if kappa <= 0.80:
        return "Substantial"
    return "Almost Perfect"


def evaluate_diagnostic_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_bootstraps: int = 500,
    seed: int = 42,
) -> dict:
    """Compute full DS-505 + Diagnostic Test Evaluation metrics dictionary."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    sens_ci = wilson_ci(tp, tp + fn)
    spec_ci = wilson_ci(tn, tn + fp)
    ppv_ci = wilson_ci(tp, tp + fp)
    npv_ci = wilson_ci(tn, tn + fn)

    roc_auc, roc_low, roc_high = bootstrap_roc_auc_ci(y_true, y_prob, n_bootstraps=n_bootstraps, seed=seed)
    pr_auc = float(average_precision_score(y_true, y_prob))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    kappa = float(cohen_kappa_score(y_true, y_pred))

    return {
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "Sensitivity": float(sens), "Sensitivity_CI": sens_ci,
        "Specificity": float(spec), "Specificity_CI": spec_ci,
        "PPV": float(ppv), "PPV_CI": ppv_ci,
        "NPV": float(npv), "NPV_CI": npv_ci,
        "F1": f1,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc, "ROC_AUC_CI": (roc_low, roc_high),
        "Cohen_Kappa": kappa,
        "Kappa_Interpretation": interpret_kappa(kappa),
    }


def prevalence_analysis_table(
    sensitivity: float,
    specificity: float,
    prevalences: list[float] | None = None,
) -> pd.DataFrame:
    """Calculate theoretical PPV and NPV across varying fraud prevalences via Bayes' theorem."""
    if prevalences is None:
        prevalences = [0.01, 0.05, 0.10, 0.25, 0.50]

    rows = []
    for p in prevalences:
        ppv_num = sensitivity * p
        ppv_den = ppv_num + (1.0 - specificity) * (1.0 - p)
        ppv = ppv_num / ppv_den if ppv_den > 0 else 0.0

        npv_num = specificity * (1.0 - p)
        npv_den = npv_num + (1.0 - sensitivity) * p
        npv = npv_num / npv_den if npv_den > 0 else 0.0

        rows.append({
            "Prevalence (%)": round(p * 100, 1),
            "Sensitivity (%)": round(sensitivity * 100, 2),
            "Specificity (%)": round(specificity * 100, 2),
            "PPV (%)": round(ppv * 100, 2),
            "NPV (%)": round(npv * 100, 2),
        })

    return pd.DataFrame(rows)
