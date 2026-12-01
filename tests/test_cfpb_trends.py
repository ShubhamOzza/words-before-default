import pandas as pd

from wbd.analysis import cfpb_trends as T


def test_share_ci_brackets_the_share():
    m, lo, hi = T.share_ci(pd.Series([True] * 30 + [False] * 70), n_boot=500)
    assert m == 0.3 and lo < 0.3 < hi and hi - lo < 0.25


def test_yearly_counts_and_shares():
    df = pd.DataFrame({"year": [2016] * 4 + [2022] * 2,
                       "hardship_group": ["hardship", "none", "none", "contests", "hardship", "hardship"]})
    t = T.yearly(df, "hardship_group", ["hardship", "none"]).set_index(["year", "value"])
    assert t.loc[(2016, "hardship"), "share"] == 0.25 and t.loc[(2016, "none"), "share"] == 0.5
    assert t.loc[(2022, "hardship"), "share"] == 1.0 and t.loc[(2022, "hardship"), "n"] == 2
