"""Metric functions (pure: numbers in, numbers out; no files, no run logic).

Conventions:
- y is the true label (1 = churner, 0 = stays), p is the predicted probability of churn.
- "flagged" is a 0/1 array: 1 = the customer is flagged as a likely churner.
- When a ratio has a zero denominator, the metric is defined as 0.0.
"""

import math

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.metrics import log_loss as sk_log_loss


# ---------------------------------------------------------------------------
# 1. Threshold-free metrics
# ---------------------------------------------------------------------------

def pr_auc(y, p):
    """Area under the precision-recall curve (average precision)."""
    return float(average_precision_score(y, p))


def roc_auc(y, p):
    """Area under the ROC curve."""
    return float(roc_auc_score(y, p))


def log_loss(y, p):
    """Log-loss (lower is better)."""
    return float(sk_log_loss(y, p, labels=[0, 1]))


def brier(y, p):
    """Brier score = mean squared error of the probability (lower is better)."""
    return float(brier_score_loss(y, p))


# ---------------------------------------------------------------------------
# 2. Confusion counts and threshold metrics
# ---------------------------------------------------------------------------

def confusion_counts(y, flagged):
    """Return (tp, fp, fn, tn). tp = churner flagged, fp = non-churner flagged."""
    y = np.asarray(y).astype(int)
    flagged = np.asarray(flagged).astype(int)

    tp = int(np.sum((y == 1) & (flagged == 1)))
    fp = int(np.sum((y == 0) & (flagged == 1)))
    fn = int(np.sum((y == 1) & (flagged == 0)))
    tn = int(np.sum((y == 0) & (flagged == 0)))

    return tp, fp, fn, tn


def safe_divide(numerator, denominator):
    """numerator / denominator, or 0.0 when the denominator is 0."""
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def accuracy(y, flagged):
    """Share of all customers that are classified correctly."""
    tp, fp, fn, tn = confusion_counts(y, flagged)
    return safe_divide(tp + tn, tp + fp + fn + tn)


def precision(y, flagged):
    """Share of flagged customers that really churn. 0.0 if nobody is flagged."""
    tp, fp, fn, tn = confusion_counts(y, flagged)
    return safe_divide(tp, tp + fp)


def recall(y, flagged):
    """Share of churners that are flagged. 0.0 if there are no churners."""
    tp, fp, fn, tn = confusion_counts(y, flagged)
    return safe_divide(tp, tp + fn)


def f1(y, flagged):
    """Harmonic mean of precision and recall. 0.0 if both are 0."""
    p = precision(y, flagged)
    r = recall(y, flagged)
    return safe_divide(2 * p * r, p + r)


def specificity(y, flagged):
    """Share of non-churners that are NOT flagged. 0.0 if there are no non-churners."""
    tp, fp, fn, tn = confusion_counts(y, flagged)
    return safe_divide(tn, tn + fp)


# ---------------------------------------------------------------------------
# 3. Flagging rules
# ---------------------------------------------------------------------------

def flag_by_threshold(p, threshold):
    """Flag every customer with probability >= threshold."""
    return (np.asarray(p) >= threshold).astype(int)


def number_to_flag(k, n):
    """ceil(k * n). The product is rounded to 9 digits first, so 0.1 * 10 does not become 2."""
    return int(math.ceil(round(k * n, 9)))


def flag_top_k(p, k):
    """Flag the ceil(k * n) highest-probability customers.

    Ties: rows are sorted with a STABLE sort on -p, so among equal probabilities
    the row that comes first in the input is flagged first. Exactly ceil(k * n) rows are flagged.
    """
    p = np.asarray(p)
    how_many = number_to_flag(k, len(p))

    order = np.argsort(-p, kind="stable")
    flagged = np.zeros(len(p), dtype=int)
    flagged[order[:how_many]] = 1

    return flagged


# ---------------------------------------------------------------------------
# 4. Top-k metrics
# ---------------------------------------------------------------------------

def topk_recall(y, p, k):
    """Recall when the top k share is flagged."""
    return recall(y, flag_top_k(p, k))


def topk_precision(y, p, k):
    """Precision when the top k share is flagged."""
    return precision(y, flag_top_k(p, k))


def lift(y, flagged):
    """Precision of the flagged group divided by the churn rate (prevalence). 0.0 if prevalence is 0."""
    prevalence = float(np.mean(y))
    return safe_divide(precision(y, flagged), prevalence)


def topk_lift(y, p, k):
    """Lift when the top k share is flagged."""
    return lift(y, flag_top_k(p, k))


# ---------------------------------------------------------------------------
# 5. Threshold that reaches a target recall
# ---------------------------------------------------------------------------

def threshold_for_target_recall(y, p, target):
    """The HIGHEST threshold t such that flagging p >= t gives recall >= target.

    Recall only changes at the probabilities of churners. Let need = ceil(target * number_of_churners).
    The answer is the need-th highest probability among churners: flagging p >= that value
    catches at least `need` churners (more if there are ties), and any higher threshold catches fewer.
    Computed only on the y and p given (never pass test data to choose a threshold).
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p)

    churner_probabilities = np.sort(p[y == 1])[::-1]    # highest first
    need = number_to_flag(target, len(churner_probabilities))
    need = max(need, 1)

    return float(churner_probabilities[need - 1])


# ---------------------------------------------------------------------------
# 6. Improvement of XGBoost over LR (positive = XGB better)
# ---------------------------------------------------------------------------

HIGHER_IS_BETTER = ["pr_auc", "roc_auc", "accuracy", "precision", "recall", "f1", "specificity", "lift"]
LOWER_IS_BETTER = ["log_loss", "brier"]


def improvement(metric_name, xgb_value, lr_value):
    """Improvement of XGB over LR. Positive always means XGB is better.

    Higher-is-better metrics: XGB - LR. Lower-is-better metrics (log_loss, brier): LR - XGB.
    """
    if metric_name in HIGHER_IS_BETTER:
        return xgb_value - lr_value

    if metric_name in LOWER_IS_BETTER:
        return lr_value - xgb_value

    raise ValueError("Unknown metric name: " + str(metric_name))
