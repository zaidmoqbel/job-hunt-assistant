import pytest

from app.metrics import cosine, precision_at_k, spearman


def test_precision_at_k():
    scores = [90, 80, 70, 60, 50, 40]
    labels = ["good", "bad", "good", "maybe", "good", "good"]
    assert precision_at_k(scores, labels, k=3) == pytest.approx(2 / 3)
    assert precision_at_k(scores, labels, k=1) == 1.0
    assert precision_at_k([], [], k=5) == 0.0


def test_spearman_perfect_inverse_and_ties():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) is None          # no variance: undefined
    assert spearman([1], [1]) is None
    # ties: [1,2,2,3] vs [1,2,3,4] is high but not perfect
    assert 0.9 < spearman([1, 2, 2, 3], [1, 2, 3, 4]) < 1.0


def test_cosine():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 1]) == 0.0
