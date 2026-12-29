from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.gondar_adarash import scissors
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    for i,m in enumerate(parts):
        for x in ((-.48,0),(0,.48),(-.48,0,.48))[i]:
            for a,b in product((-1,1),repeat=2):
                w = .18+draft*x
                p = (x,17+w*(a+b)/2,w*(b-a)/.8)
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for m in parts[:2]:
        for u,v in product((-.52,.52),repeat=2):
            p = (0,17+(u+v)/2,(v-u)/.8)
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('draft',[.02,.06,.1])
def test_lap(draft):
    parts = [m for _,m in scissors(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    def integral(x):
        return 8*(.18**2*x+draft**2*x**3/3)
    assert sum(m.volume for m in parts)==pytest.approx(
        (.96*(2*15.6*1.04-1.04**2)+integral(.94)-integral(.48))/.8)


@pytest.mark.parametrize('i,k',list(product(range(3),range(3))))
def test_damage(i,k):
    parts = [m for _,m in scissors()]
    parts[i].apply_translation(.05*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.06)


def test_vault():
    counts = Counter()
    for role,m in builder('gondar_adarash')():
        counts[role] += 1
        if role in ('rise','fall'):
            _,y,z = m.vertices.T
            np.testing.assert_allclose((y+.8*abs(z))[y>19],26)
            assert abs(z).max()==pytest.approx(12)
        if role=='drop':
            _,y,z = m.vertices.T
            np.testing.assert_allclose((y+.4*abs(z))[y>y.min()],16.48)
            assert y.min()==pytest.approx(14.02-.4*abs(z.mean()))
    assert counts['drift']==counts['rise']==counts['fall']==21
    assert counts['panel']==240
    assert counts['drop']==counts['cross']==126
    assert counts['board']==152
