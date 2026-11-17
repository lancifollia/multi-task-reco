import pytest
import numpy as np
from metric import auc, log_loss
from sklearn import metrics as sklearn_metrics


def test_auc_hand_example():
    labels = [1, 0, 1, 0, 0]
    preds = [0.9, 0.3, 0.6, 0.7, 0.1]
    assert np.isclose(auc(labels, preds), 5 / 6)

    preds = [0.5, 0.4, 0.6, 0.3, 0.2]
    assert np.isclose(auc(labels, preds), 1.0)

    preds = [0.15, 0.4, 0.1, 0.3, 0.2]
    assert np.isclose(auc(labels, preds), 0.0)

def test_auc_constant_pred():
    labels = [1, 0, 1, 0, 0]
    preds = [0.5, 0.5, 0.5, 0.5, 0.5]
    assert np.isclose(auc(labels, preds), 0.5)

def test_auc_corner_case():
    labels = [1, 1]
    preds = [0.5, 0.6]
    with pytest.raises(ValueError):
        auc(labels, preds)

def test_auc_compare_with_sklearn():
    n = 1000
    rng = np.random.default_rng(42)
    labels = (rng.random(n) < 0.02).astype(int)
    preds = np.round(rng.random(n), 2)
    assert np.isclose(auc(labels, preds), sklearn_metrics.roc_auc_score(labels, preds))

def test_logloss_corner_cases():
    labels = [1, 0]
    preds = [1.0, 1.0]
    print(log_loss(labels, preds))
    print(sklearn_metrics.log_loss(labels, preds))
    assert np.isclose(log_loss(labels, preds), sklearn_metrics.log_loss(labels, preds))

    preds = [0.0, 0.0]
    assert np.isclose(log_loss(labels, preds), sklearn_metrics.log_loss(labels, preds))

def test_logloss_compare_with_sklearn():
    n = 1000
    rng = np.random.default_rng(42)
    labels = (rng.random(n) < 0.02).astype(int)
    preds = rng.random(n)
    assert np.isclose(log_loss(labels, preds), sklearn_metrics.log_loss(labels, preds))
