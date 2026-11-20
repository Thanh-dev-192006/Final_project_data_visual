"""Tests for src/metrics.py with tiny examples that can be checked by hand."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from src import metrics


# ---------- confusion counts and threshold metrics ----------

def test_confusion_counts():
    y = [1, 1, 0, 0, 1]
    flagged = [1, 0, 1, 0, 1]
    # tp: rows 0 and 4; fn: row 1; fp: row 2; tn: row 3
    assert metrics.confusion_counts(y, flagged) == (2, 1, 1, 1)


def test_threshold_metrics_values():
    y = [1, 1, 0, 0, 1]
    flagged = [1, 0, 1, 0, 1]
    assert metrics.accuracy(y, flagged) == pytest.approx(3 / 5)
    assert metrics.precision(y, flagged) == pytest.approx(2 / 3)
    assert metrics.recall(y, flagged) == pytest.approx(2 / 3)
    assert metrics.f1(y, flagged) == pytest.approx(2 / 3)
    assert metrics.specificity(y, flagged) == pytest.approx(1 / 2)


def test_nobody_flagged_gives_zero_precision_and_f1():
    y = [1, 0, 1]
    flagged = [0, 0, 0]
    assert metrics.precision(y, flagged) == 0.0
    assert metrics.f1(y, flagged) == 0.0
    assert metrics.recall(y, flagged) == 0.0


def test_no_churners_gives_zero_recall():
    y = [0, 0, 0]
    flagged = [1, 0, 0]
    assert metrics.recall(y, flagged) == 0.0
    assert metrics.specificity(y, flagged) == pytest.approx(2 / 3)


def test_no_non_churners_gives_zero_specificity():
    y = [1, 1]
    flagged = [1, 0]
    assert metrics.specificity(y, flagged) == 0.0


# ---------- top-k ----------

def test_flag_top_k_simple():
    p = [0.9, 0.1, 0.5, 0.7]
    # k = 0.5 -> 2 rows -> 0.9 and 0.7
    assert list(metrics.flag_top_k(p, 0.5)) == [1, 0, 0, 1]


def test_flag_top_k_rounds_up():
    p = [0.9, 0.8, 0.7, 0.6, 0.5]
    # 0.3 * 5 = 1.5 -> ceil = 2
    assert metrics.flag_top_k(p, 0.3).sum() == 2


def test_flag_top_k_float_product_does_not_round_up_wrongly():
    # 0.1 * 10 is exactly 1 flagged row, not 2
    assert metrics.flag_top_k(np.linspace(0, 1, 10), 0.1).sum() == 1
    # 0.3 * 20 is exactly 6 flagged rows, not 7
    assert metrics.flag_top_k(np.linspace(0, 1, 20), 0.3).sum() == 6


def test_flag_top_k_ties_take_earlier_rows_first():
    p = [0.5, 0.5, 0.5, 0.1]
    assert list(metrics.flag_top_k(p, 0.5)) == [1, 1, 0, 0]


def test_topk_metrics_by_hand():
    y = [1, 0, 1, 0, 0, 0, 0, 1, 0, 0]
    p = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    # top 30% = 3 rows (0.9, 0.8, 0.7) -> labels 1, 0, 1 -> tp = 2, churners in total = 3
    assert metrics.topk_recall(y, p, 0.3) == pytest.approx(2 / 3)
    assert metrics.topk_precision(y, p, 0.3) == pytest.approx(2 / 3)
    # prevalence = 0.3, lift = (2/3) / 0.3
    assert metrics.topk_lift(y, p, 0.3) == pytest.approx((2 / 3) / 0.3)


def test_topk_with_ceil_rounding():
    y = [1, 0, 0, 1, 0]
    p = [0.9, 0.8, 0.7, 0.6, 0.1]
    # 0.3 * 5 = 1.5 -> 2 rows (0.9, 0.8) -> tp = 1, 2 churners in total
    assert metrics.topk_recall(y, p, 0.3) == pytest.approx(1 / 2)
    assert metrics.topk_precision(y, p, 0.3) == pytest.approx(1 / 2)


def test_topk_with_ties_uses_input_order():
    y = [0, 1, 1, 0]
    p = [0.5, 0.5, 0.5, 0.5]
    # all tied: top 50% = first 2 rows (labels 0, 1) -> tp = 1
    assert metrics.topk_recall(y, p, 0.5) == pytest.approx(1 / 2)
    assert metrics.topk_precision(y, p, 0.5) == pytest.approx(1 / 2)
    assert metrics.topk_lift(y, p, 0.5) == pytest.approx(1.0)


# ---------- threshold for target recall ----------

def test_threshold_for_target_recall_by_hand():
    y = [1, 1, 1, 1, 0, 0]
    p = [0.9, 0.8, 0.6, 0.4, 0.7, 0.2]
    # churner probabilities, highest first: 0.9, 0.8, 0.6, 0.4
    assert metrics.threshold_for_target_recall(y, p, 0.5) == pytest.approx(0.8)   # need 2
    assert metrics.threshold_for_target_recall(y, p, 0.6) == pytest.approx(0.6)   # need ceil(2.4) = 3
    assert metrics.threshold_for_target_recall(y, p, 1.0) == pytest.approx(0.4)   # need 4


def test_threshold_for_target_recall_is_highest_and_reaches_target():
    rng = np.random.default_rng(0)
    p = rng.random(200)
    y = (rng.random(200) < p).astype(int)

    for target in [0.6, 0.7, 0.8]:
        threshold = metrics.threshold_for_target_recall(y, p, target)

        achieved = metrics.recall(y, metrics.flag_by_threshold(p, threshold))
        assert achieved >= target

        # the next higher probability value in the data gives a recall below the target
        higher = np.sort(p[p > threshold])
        next_threshold = higher[0]
        lower_recall = metrics.recall(y, metrics.flag_by_threshold(p, next_threshold))
        assert lower_recall < target


def test_threshold_for_target_recall_with_ties():
    y = [1, 1, 1, 1]
    p = [0.5, 0.5, 0.5, 0.2]
    # need 3 of 4 at target 0.75 -> threshold 0.5, recall = 3/4
    assert metrics.threshold_for_target_recall(y, p, 0.75) == pytest.approx(0.5)


# ---------- improvement sign ----------

def test_improvement_higher_is_better():
    assert metrics.improvement("pr_auc", 0.70, 0.65) == pytest.approx(0.05)
    assert metrics.improvement("recall", 0.4, 0.5) == pytest.approx(-0.1)


def test_improvement_lower_is_better():
    assert metrics.improvement("log_loss", 0.40, 0.45) == pytest.approx(0.05)
    assert metrics.improvement("brier", 0.15, 0.14) == pytest.approx(-0.01)


def test_improvement_unknown_metric():
    with pytest.raises(ValueError):
        metrics.improvement("mcc", 1.0, 0.5)


# ---------- threshold-free ----------

def test_pr_auc_of_constant_predictor_is_prevalence():
    y = [1, 0, 0, 1, 0, 0, 0, 0]
    p = [0.3] * 8
    assert metrics.pr_auc(y, p) == pytest.approx(0.25)


def test_roc_auc_log_loss_brier_basic():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    assert metrics.roc_auc(y, p) == pytest.approx(1.0)
    assert metrics.log_loss(y, p) == pytest.approx(-(np.log(0.9) + np.log(0.8)) * 2 / 4)
    assert metrics.brier(y, p) == pytest.approx((0.01 + 0.04 + 0.04 + 0.01) / 4)


def test_lift_of_flagged_group():
    y = [1, 0, 0, 0]
    flagged = [1, 1, 0, 0]
    # precision = 1/2, prevalence = 1/4 -> lift = 2
    assert metrics.lift(y, flagged) == pytest.approx(2.0)
