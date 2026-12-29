from collections import Counter
import numpy as np
import pytest
from core.architecture.wakayama_kaidan import splice
from core.architecture.timber_monuments import builder


def fit(parts):
    heel,toe,p,q = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    assert len(heel & toe)==58
    for key in (p,q):
        assert len(heel & key)==len(toe & key)==8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('piece',range(4))
def test_shift(axis,piece):
    parts = list(splice(-3))
    fit(parts)
    parts[piece][1].apply_translation(np.eye(3)[axis]*.05)
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('center',[-3,-1,1,3])
def test_fill(center):
    parts = list(splice(center))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(24*.56+2*.2*.2*.48)


def test_pilgrimage():
    counts = Counter()
    steps = []
    for role,m in builder('wakayama_kaidan')():
        counts[role]+=1
        if role=='tread':
            steps.append(m.bounds)
    assert counts['heel']==counts['toe']==20 and counts['key']==40
    assert counts['packer']==1200 and counts['lamp']==60
    assert counts['pile']==126 and counts['kawara']>30000
    np.testing.assert_allclose(np.array(steps)[:,1,1],4+np.arange(1,301)/5)
    for i,run in enumerate(np.array(steps).reshape(5,60,2,3)):
        np.testing.assert_allclose(run[:-1,1-i%2,0],run[1:,i%2,0],atol=1e-10)
