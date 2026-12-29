from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.punakha_lungta import comb
from core.architecture.timber_monuments import builder


def fit(parts):
    for i,m in enumerate(parts[:8]):
        for h in (i-8,i-7):
            for z in (-8,-2):
                for s in (-1,1):
                    p = [s*.14*(1+.045*h),h,z+.2]
                    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        if i:
            for z in (-6,-5,-4,-3):
                for leaf in parts[i-1:i+1]:
                    assert np.linalg.norm(leaf.vertices-[.43,i-7.76,z],axis=1).min()<1e-8
    for m,z in zip(parts[8:],(-8,-2)):
        for h in (-8,0):
            assert np.linalg.norm(m.vertices-[.14*(1+.045*h),h,z+.2],axis=1).min()<1e-8


@pytest.fixture(scope='module')
def stock():
    return [m for _,m in comb()]


@pytest.mark.parametrize('i,axis',list(product(range(10),range(3))))
def test_displacement(stock,i,axis):
    parts = stock.copy()
    parts[i] = parts[i].copy().apply_translation(.06*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_comb(stock):
    fit(stock)
    assert all(m.is_volume for m in stock)
    assert sum(m.volume for m in stock)==pytest.approx(.86*(80+36*2.75))


def test_bearing():
    counts = Counter()
    noses,spans = [],[]
    for role,m in builder('punakha_lungta')():
        counts[role] += 1
        if role=='ochre' and abs(m.bounds[1,1])<1e-7:
            noses.append(m.bounds)
        if role=='stringer' and m.bounds[0,2]==-10:
            spans.append(m.bounds)
    assert len(noses)==42 and len(spans)==21
    for a,b in spans:
        seats = [min(b[2],d[2])-max(a[2],c[2]) for c,d in noses
                 if c[0]<a[0]<b[0]<d[0] and abs(d[1]-a[1])<1e-7]
        assert seats==pytest.approx([2,2])
    assert counts['drawpin']==84 and counts['cord']==340
    assert counts['slate']==4144
