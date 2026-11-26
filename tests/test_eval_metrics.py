import math

import pytest

from evals.retrieval.run_retrieval import dcg, score_query


def test_perfect_ranking_scores_one():
    judged = {"a": 2, "b": 1, "c": 0}
    s = score_query(["a", "b", "c"], judged)
    assert s["ndcg"] == pytest.approx(1.0) and s["recall"] == 1.0 and s["mrr"] == 1.0


def test_worse_ranking_scores_lower_and_counts_unjudged():
    judged = {"a": 2, "b": 1}
    s = score_query(["x", "b", "a"], judged)
    assert 0 < s["ndcg"] < 1
    assert s["mrr"] == pytest.approx(1 / 3)
    assert s["unjudged"] == 1


def test_no_relevant_docs_is_excluded_not_zero():
    s = score_query(["a"], {"a": 0})
    assert s["ndcg"] is None and s["recall"] is None and s["mrr"] is None


def test_dcg_formula():
    assert dcg([2, 0, 1]) == pytest.approx(3 + 0 + 1 / math.log2(4))
