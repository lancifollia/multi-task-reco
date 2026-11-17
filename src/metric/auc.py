import numpy as np


def auc(labels, preds):
    if not np.isin(labels, [0, 1]).all():
        raise ValueError('AUC: There is a label that is neither 0 nor 1.')

    labels = np.asarray(labels)
    preds = np.asarray(preds, dtype=np.float64)
    pos = preds[labels == 1]
    neg = preds[labels == 0]
    neg.sort()

    if pos.size == 0 or neg.size == 0:
        raise ValueError(
            'AUC: the numbers of positive and negative samples must be greater than 0'
            f' (got {pos.size} positive, {neg.size} negative).'
        )

    left_indices = np.searchsorted(neg, pos, side='left')
    right_indices = np.searchsorted(neg, pos, side='right')

    wins = left_indices.sum()
    ties = (right_indices - left_indices).sum()
    return (wins + 0.5 * ties) / (pos.size * neg.size)
