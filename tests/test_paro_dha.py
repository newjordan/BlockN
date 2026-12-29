from collections import Counter
import numpy as np
import pytest
from core.architecture.paro_dha import tails
from core.architecture.timber_monuments import builder


def fit(parts):
    a,b,p,q,c,r,s = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    for lower,upper,pair in ((a,b,(p,q)),(b,c,(r,s))):
        assert len(lower & upper)==10
        for key in pair:
            assert len(lower & key)==len(upper & key)==8
            assert len(lower & upper & key)==4


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('piece',range(7))
def test_damage(axis,piece):
    parts = list(tails())
    fit(parts)
    parts[piece][1].apply_translation(.08*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('flare',[.03,.07,.11])
def test_butterfly(flare):
    parts = list(tails(flare))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(
        .72*.5*(2.6+3.3+4)+4*.26*.3*(.2+flare))


def test_precinct():
    counts = Counter()
    for role,m in builder('paro_dha')():
        counts[role]+=1
        if role=='prow':
            x,y,z = m.bounds[0]
            assert min(abs(m.bounds[:,0]))==pytest.approx(24-2.4-(y-5)/4)
    assert counts['prow']==counts['heel']==200 and counts['butterfly']==800
    assert counts['seat']==1152 and counts['rafter']==244
