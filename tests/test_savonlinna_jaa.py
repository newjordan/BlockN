from collections import Counter
import numpy as np
import pytest
from core.architecture.savonlinna_jaa import members, partner, PEAKS
from core.architecture.timber_monuments import builder


def fit(parts):
    beam,mast,*keys = parts
    for key in keys:
        throat = [p for p in key.vertices if abs(p[0])<.5]
        assert len(throat)==8
        for p in throat:
            assert np.linalg.norm(mast.vertices-p,axis=1).min()<1e-8
        assert key.bounds[1,1]==pytest.approx(beam.bounds[0,1])
    for r,h in ((.4,6),(.4,6.6),(.6,6.6),(.6,7.2)):
        for x in (-r,r):
            for z in (-r,r):
                for m in (beam,mast):
                    assert np.linalg.norm(m.vertices-[x,h,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_shift(part,axis):
    parts = [m for _,m in partner(36)]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    for peak in set(PEAKS):
        parts = [m for _,m in partner(peak)]
        assert all(m.is_volume for m in parts)
        assert sum(m.volume for m in parts)==pytest.approx(
            32*1.6*1.2+1.6**2*(peak-7.2)+.8**2*.75+2*1.8*.24*.35)
        for k in (2,3):
            parts = [m for _,m in partner(peak)]
            m = parts[k]
            m.vertices[m.vertices[:,1]<6,1]=5.65
            with pytest.raises(AssertionError):
                fit(parts)


def test_hall():
    assert builder('savonlinna_jaa') is members
    c = Counter(role for role,m in members())
    assert c['mast']==c['birch']==6 and c['key']==12
    assert c['seat']==2880 and c['blue']+c['linen']==24576
    assert c['post']==c['ishi']==45
