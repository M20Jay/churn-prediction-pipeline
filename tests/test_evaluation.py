import numpy as np
from src.evaluation import total_cost, best_threshold


def test_total_cost_small_example():
    y = np.array([1, 1, 0, 0])
    flagged = np.array([1, 0, 1, 0])
    # 2 offers (2) + 1 missed churner (5) = 7
    assert total_cost(y, flagged) == 7


def test_flag_everyone_costs_one_offer_each():
    y = np.array([1, 0, 0, 1, 0])
    assert total_cost(y, np.ones(5, dtype=int)) == 5


def test_flag_nobody_costs_loss_for_each_churner():
    y = np.array([1, 0, 0, 1, 0])
    assert total_cost(y, np.zeros(5, dtype=int)) == 10


def test_costs_can_be_changed():
    y = np.array([1, 1, 0, 0])
    flagged = np.array([1, 0, 1, 0])
    assert total_cost(y, flagged, offer_cost=2, loss_cost=10) == 14


def test_perfect_scores_flag_exactly_the_churners():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.3, 0.2, 0.1])
    t, cost = best_threshold(y, p)
    assert cost == 2
    assert ((p >= t).astype(int) == y).all()


def test_returned_cost_is_the_true_minimum():
    rng = np.random.default_rng(0)
    p = rng.random(300)
    y = (rng.random(300) < p).astype(int)
    t, cost = best_threshold(y, p)
    brute = min(total_cost(y, (p >= c).astype(int)) for c in np.unique(p))
    assert cost == brute
    assert total_cost(y, (p >= t).astype(int)) == cost


def test_ties_return_the_lower_threshold():
    # Two churners, p = 0.4 and 0.8, and a missed churner costs the same as an offer (1).
    # t=0.4 flags both: 2 offers = 2.   t=0.8 flags one: 1 offer + 1 missed = 2.   A tie.
    y = np.array([1, 1])
    p = np.array([0.4, 0.8])
    t, cost = best_threshold(y, p, offer_cost=1, loss_cost=1)
    assert cost == 2
    assert t == 0.4


def test_with_honest_probabilities_threshold_is_near_one_over_five():
    # Flag when p * loss_cost > offer_cost, that is p > 1/5 = 0.2
    rng = np.random.default_rng(1)
    p = rng.random(5_000)
    y = (rng.random(5_000) < p).astype(int)
    t, _ = best_threshold(y, p)
    assert abs(t - 0.2) < 0.05
