import pytest


def test_pairing_and_zero_effect():
    from experiments.analyze import paired_stats
    r=paired_stats([1,2,3],[1,2,3])
    assert r['p']==1 and r['mean_delta']==0 and r['rank_biserial']==0
    r=paired_stats([4,5,6,7,8],[1,2,3,4,5])
    assert r['mean_delta']==-3 and r['rank_biserial']==-1


def test_confidence_interval():
    from experiments.analyze import mean_ci
    assert mean_ci([4,4,4])==(4,4)
    lo,hi=mean_ci([1,2,3,4,5])
    assert lo<3<hi


def test_roundoff_ties_are_not_also_wins():
    from experiments.analyze import paired_stats
    r=paired_stats([1,2],[1-1e-12,2])
    assert r['win_rate']==0 and r['tie_rate']==1
