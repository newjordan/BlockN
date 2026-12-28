from collections import Counter
import numpy as np
import pytest
from core.architecture import zosen, timber_monuments


def fit(parts):
    assert Counter(r for r,m in parts)==dict(sleeper=1,bed=1,jaw=2,upper=1,lower=1)
    assert all(m.is_volume for r,m in parts)
    stock = dict(parts)
    upper,lower = stock['upper'],stock['lower']
    assert np.isclose(stock['sleeper'].bounds[1,1],stock['bed'].bounds[0,1])
    assert np.isclose(stock['bed'].bounds[1,1],lower.bounds[0,1])
    assert np.isclose(upper.bounds[1,1],1.4)
    for x in (-1.65,1.65):
        for z in (-.4,.4):
            for m in (upper,lower):
                assert np.linalg.norm(m.vertices-[x,1+.15*x,z],axis=1).min()<1e-8
    for role,m in parts:
        if role=='jaw':
            assert np.isclose(m.bounds[0,1],stock['sleeper'].bounds[1,1])
            for x in m.bounds[:,0]:
                for y in (.6,1.4):
                    for z in (-.4,.4):
                        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


def test_folding_wedges():
    fit(list(zosen.cradle()))


@pytest.mark.parametrize('fault',['missing','jaw','upper','lower','bed'])
def test_damage(fault):
    parts = list(zosen.cradle())
    if fault=='missing':
        parts.pop()
    else:
        dict(parts)[fault].apply_translation([.6,0,0] if fault in ('upper','lower') else [0,.15,0])
    with pytest.raises(AssertionError):
        fit(parts)


def test_dual_slips():
    counts = Counter()
    for role,m in timber_monuments.builder('zosen')():
        counts[role] += 1
        if role=='brace':
            assert abs(m.centroid[2])<=28.001
        if role=='principal':
            assert abs(m.centroid[2])<=20.001
        if role=='keel':
            assert np.allclose(m.bounds[:,1],[1.4,2])
        if role=='floor':
            assert np.isclose(m.bounds[0,1],2)
    assert counts['rib']==2304 and counts['hull']==1536
    assert counts['upper']==counts['lower']==46 and counts['keel']==2
    assert counts['tie']==15 and counts['queen']==22 and counts['gate']==18
