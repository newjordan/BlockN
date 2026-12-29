from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.shanxi_xitai import anchor
from core.architecture.timber_monuments import builder


def fit(parts,d):
    rock,foot,beam,shore,key = parts
    def hit(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,t in product((-1,1),repeat=2):
        hit(foot,(s*.68,-9,-.75+t*.75))
        hit(shore,(s*.36,-9,-.7+t*.42))
        for y in (0,.8):
            for m in (rock,beam):
                hit(m,(s*.4,y,3))
            for m in (beam,shore):
                hit(m,(s*.19,y,-7+t*.25))
        for y in (.8,1.05-d*s*.19):
            for m in (shore,key):
                hit(m,(s*.19,y,-7+t*.14))


@pytest.mark.parametrize('d',[.04,.09,.15])
def test_stock(d):
    parts = [m for _,m in anchor(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[0].volume==pytest.approx(4*24*5-.8*.8*3)
    expected = .8*.8*13+.72*.84*9+.38*.5*.48+.94*.25*.28
    assert sum(m.volume for m in parts[2:])==pytest.approx(expected)


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in anchor()]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_streets():
    counts = Counter()
    stations = set()
    flights = Counter()
    for role,m in builder('shanxi_xitai')():
        counts[role] += 1
        if role=='needle':
            x,y,z = m.bounds[0]
            stations.add((round(x+.4),y))
        if role=='tread' and m.bounds[0,2]==-12:
            x,y,_ = m.bounds[1]
            flights[round(y,2)] += 1
    assert stations=={(x,y) for w,y in [(48,10),(44,34),(44,58)] for x in range(-w,w+1,4)}
    assert flights==Counter(round(11.6+i*.2,2) for i in range(1,241))
    assert counts['shore']==counts['wedge']==counts['needle']==71
    assert counts['tile']+counts['glaze']==18360
