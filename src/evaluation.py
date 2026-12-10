"""Cost-based decision rule for the churn model.

total cost = (number flagged) * offer_cost + (churners not flagged) * loss_cost
A customer is flagged when proba >= threshold.
"""
import numpy as np


def total_cost(y_true, flagged, offer_cost=1, loss_cost=5):
    y_true = np.asarray(y_true)
    flagged = np.asarray(flagged)
    offers = flagged.sum()
    missed = ((y_true == 1) & (flagged == 0)).sum()
    return offers * offer_cost + missed * loss_cost


def best_threshold(y_true, proba, offer_cost=1, loss_cost=5):
    """Try every distinct value in `proba` as a threshold (flag when proba >= t).

    Return (threshold, cost) for the threshold with the lowest total cost.
    If two thresholds tie, return the lower one.
    """
    proba = np.asarray(proba)
    best_t = None
    best_cost = None
    for t in np.unique(proba):  # sorted, lowest first
        flagged = (proba >= t).astype(int)
        cost = total_cost(y_true, flagged, offer_cost, loss_cost)
        if best_cost is None or cost < best_cost:
            best_t = t
            best_cost = cost
    return best_t, best_cost
