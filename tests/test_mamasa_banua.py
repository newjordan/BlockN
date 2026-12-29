from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.mamasa_banua import saddle, house, sweep
from core.architecture.timber_monuments import builder


def fit(parts):
    for m,l,r in zip(parts,(-.4,.24,-.18,-.56),(-.24,.4,.18,.56)):
        for p in product((l,r),(.3,.42),(-.06,.06)):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_shift(i,d):
    parts = [m for _,m in saddle()]
    parts[i].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in saddle()]
    fit(parts)
    assert all(m.body_count==1 and m.is_volume for m in parts)
    channel = 4*(.8*.16+.32*.44)
    king = .64**2+.36*.4*(.55-.16)
    assert sum(m.volume for m in parts)==pytest.approx(channel+king+.12**2*(1.12-.32-.36))


def test_bearings():
    for role,m in house():
        x,y,z = m.vertices.T
        h = y-sweep(z)
        if role=='rib':
            h += .9*(abs(x)-.4)
        if role in ('west','east','rib'):
            assert min(h)==pytest.approx(0)
        if role=='stem':
            assert sorted(h)[-4:]==pytest.approx([-1]*4)
        if role=='king':
            assert min(h)==pytest.approx(-1)


def test_court():
    c = Counter(r for r,m in builder('mamasa_banua')())
    assert c['west']==c['east']==c['king']==c['bolt']==63
    assert c['post']==225 and c['rib']==1008
    assert sum(c[k] for k in ('reed','leaf','fern','brass'))-90==18144
