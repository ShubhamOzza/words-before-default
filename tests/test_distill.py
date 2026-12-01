import numpy as np

from wbd.models import distill as D


def test_hardship_group_covers_every_type():
    groups = {t: D.hardship_group(t) for t in D.hs.HARDSHIP_TYPES}
    assert groups["none"] == "none"
    assert {t for t, g in groups.items() if g == "contests"} == {"dispute", "fraud_claim", "servicing_error"}
    assert groups["job_loss"] == groups["unspecified_hardship"] == groups["other"] == "hardship"


def test_false_or_misleading_not_distilled():
    assert "false_or_misleading" not in D.REG_F_USED and len(D.REG_F_USED) == len(D.hs.REG_F) - 1


def test_select_and_fit_learn_a_separable_task():
    rng = np.random.default_rng(0)
    y = np.array(["a", "b", "c"] * 40)
    centers = {"a": 0, "b": 3, "c": 6}
    X = np.vstack([rng.normal(centers[v], 0.5, 4) for v in y])
    Xs = {"tfidf": X, "emb": X}
    ch = D.select(Xs, y, binary=False)
    assert ch["kind"] in {"tfidf", "emb", "ensemble"} and ch["cv"] > 0.9
    classes, P = D.proba(D.fit(Xs, y, ch), Xs)
    assert (classes[P.argmax(1)] == y).mean() > 0.95


def test_boot_kappa_ci_contains_point_and_diff_of_self_is_zero():
    rng = np.random.default_rng(1)
    ref = rng.choice(list("abc"), 200)
    a = np.where(rng.random(200) < 0.7, ref, rng.choice(list("abc"), 200))
    lo, hi = D.boot_kappa(ref, a, n=300)
    assert lo < hi and 0.4 < lo < hi < 0.8
    assert D.boot_kappa(ref, a, a, n=50) == [0.0, 0.0]
