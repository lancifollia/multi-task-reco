import numpy as np


def _validate_input(labels, preds):
    if len(labels.shape) != 1 or len(preds.shape) != 1:
        raise ValueError('labels and preds must be 1-D arrays')

    if not np.isin(labels, [0, 1]).all():
        raise ValueError('labels must be 0 or 1')

    if labels.shape[0] != preds.shape[0]:
        raise ValueError(
            'labels and preds must have the same length'
            f' (got {labels.shape[0]} labels, {preds.shape[0]} preds)'
        )

    if labels.shape[0] == 0:
        raise ValueError('labels and preds must not be empty')

    if np.any(preds < 0) or np.any(preds > 1):
        raise ValueError('preds must be in [0, 1]')


def auc(labels, preds, weights=None):
    labels = np.asarray(labels)
    preds = np.asarray(preds, dtype=np.float64)
    _validate_input(labels, preds)
    if weights is None:
        weights = np.full((labels.shape[0],), 1.0, dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
    assert (len(weights.shape) == 1) and (weights.shape[0] == labels.shape[0])

    pos = preds[labels == 1]
    pos_weights = weights[labels == 1]
    neg = preds[labels == 0]
    neg_weights = weights[labels == 0]
    neg_sorted_indices = np.argsort(neg)
    neg = neg[neg_sorted_indices]
    neg_weights_cum = np.cumulative_sum(neg_weights[neg_sorted_indices], include_initial=True)

    if pos.shape[0] == 0 or neg.shape[0] == 0:
        raise ValueError(
            'auc: the numbers of positive and negative samples must be greater than 0'
            f' (got {pos.shape[0]} positive, {neg.shape[0]} negative).'
        )

    left_indices = np.searchsorted(neg, pos, side='left')
    right_indices = np.searchsorted(neg, pos, side='right')

    wins = (neg_weights_cum[left_indices] * pos_weights).sum()
    ties = ((neg_weights_cum[right_indices] - neg_weights_cum[left_indices]) * pos_weights).sum()
    
    return (wins + 0.5 * ties) / (pos_weights.sum() * neg_weights_cum[-1])


def log_loss(labels, preds):
    labels = np.asarray(labels)
    preds = np.asarray(preds, dtype=np.float64)
    _validate_input(labels, preds)

    eps = np.finfo(np.float64).eps
    preds = np.clip(preds, eps, 1-eps)
    term1 = labels * np.log(preds)
    term2 = (1 - labels) * np.log(1 - preds)
    return -1 * (term1.sum() + term2.sum()) / labels.shape[0]


def pcoc(labels, preds):
    """PCOC(Predicted Click Over Click)
    = sum of predictions / sum of labels.
    1.0 means the overall predicted level matches the observed level;
    > 1 means over-prediction, < 1 means under-prediction."""
    labels = np.asarray(labels)
    preds = np.asarray(preds, dtype=np.float64)
    _validate_input(labels, preds)

    label_sum = labels.sum()
    if label_sum == 0:
        raise ValueError('at least one positive sample must exist')

    return preds.sum() / label_sum


def calibration_bins(labels, preds, n_bins=10):
    """Bins are half-open intervals (edge_i, edge_(i+1)],
    except the first bin, which also includes the minimum."""
    labels = np.asarray(labels)
    preds = np.asarray(preds, dtype=np.float64)
    _validate_input(labels, preds)

    indices = np.argsort(preds)
    labels = labels[indices]
    preds = preds[indices]

    edges = np.quantile(preds, np.linspace(0, 1, n_bins+1))
    mean_pred = []
    mean_observed_rate = []
    row_count = []
    for i in range(n_bins):
        start_side = 'right' if i != 0 else 'left'
        start_pos = np.searchsorted(preds, edges[i], side=start_side)
        end_pos = np.searchsorted(preds, edges[i+1], side='right')
        _labels = labels[start_pos:end_pos]
        _preds = preds[start_pos:end_pos]
        if _preds.shape[0] > 0:
            mean_pred.append(_preds.mean())
            mean_observed_rate.append(_labels.mean())
            row_count.append(_preds.shape[0])

    assert sum(row_count) == preds.shape[0]
    return (np.array(mean_observed_rate),
            np.array(mean_pred),
            np.array(row_count))


def ece(labels, preds, n_bins=10):
    """ECE(Expected Calibration Error)
    = Σ_bin (n_bin / N) · |mean_pred_bin − mean_label_bin|
    """
    mean_observed_rate, mean_pred, row_count = calibration_bins(labels, preds, n_bins)
    total_rows = sum(row_count)
    error = 0.0
    for _mean_pred, _mean_observed_rate, _row_count in zip(mean_pred, mean_observed_rate, row_count):
        if _row_count == 0:
            continue
        error += (_row_count / total_rows) * np.fabs(_mean_pred - _mean_observed_rate)
    return error
